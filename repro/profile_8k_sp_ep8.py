"""Paired single-step 8K prefill with EP8 and optional M2 token SP."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time


def install_hooks(worker):
    model = worker.model_runner.get_model()
    worker.sp_forwards = 0

    def observe(_layer, _args, kwargs):
        worker.sp_forwards += int(kwargs.get("sequence_parallel", False))

    model.model.layers[0].register_forward_pre_hook(observe, with_kwargs=True)
    return {"rank": worker.rank, "layers": len(model.model.layers),
            "gpu": str(worker.device), "sp_threshold": model.sp_threshold}


def start_trace(worker, deepgemm=False):
    import torch

    runner = worker.model_runner
    execute_model = runner.execute_model
    step = 0

    def traced_execute(*args, **kwargs):
        nonlocal step
        step += 1
        with torch.cuda.nvtx.range(f"prefill_8k_step_{step}"):
            return execute_model(*args, **kwargs)

    runner.execute_model = traced_execute

    def enter(index):
        def push(_layer, _args):
            torch.cuda.nvtx.range_push(f"m2_layer_{index:02d}")
        return push

    def leave(_layer, _args, _output):
        torch.cuda.nvtx.range_pop()

    for index, layer in enumerate(runner.get_model().model.layers):
        layer.register_forward_pre_hook(enter(index))
        layer.register_forward_hook(leave)

    if deepgemm:
        from profile_deepgemm_moe import mark_modules

        mark_modules(worker)
    torch.cuda.synchronize()
    torch.distributed.barrier(device_ids=[worker.device.index])
    if os.environ.get("FULL_NSYS_TRACE") != "1":
        torch.cuda.profiler.start()
    torch.distributed.barrier(device_ids=[worker.device.index])


def stop_trace(worker):
    import torch

    torch.cuda.synchronize()
    torch.distributed.barrier(device_ids=[worker.device.index])
    if os.environ.get("FULL_NSYS_TRACE") != "1":
        torch.cuda.profiler.stop()


def sp_count(worker):
    return worker.sp_forwards


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("control", "sp"))
    parser.add_argument("--tp", type=int, choices=(4, 8), default=8)
    parser.add_argument("--deepgemm", action="store_true")
    args = parser.parse_args()
    if args.deepgemm and (args.mode != "sp" or args.tp != 8):
        parser.error("--deepgemm requires sp and TP8")

    import torch
    from measure import enable_triton_sp
    from vllm import LLM, SamplingParams
    from vllm.model_executor.layers import m2_sequence_parallel

    enable_triton_sp()
    # Keep SP weight preparation and all other options identical in both cases.
    # The control only disables dynamic dispatch into the SP forward stack.
    if args.mode == "control":
        m2_sequence_parallel.use_sp = lambda *_args, **_kwargs: False

    rank = int(os.environ["RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 8
    dp = 8 // args.tp
    smaller_tp = args.tp == 4
    limits = ({"max_model_len": 8193, "max_num_seqs": 1, "gpu_memory_utilization": 0.98,
               "num_gpu_blocks_override": 2056} if smaller_tp else
              {"max_model_len": 132096, "max_num_seqs": 4, "gpu_memory_utilization": 0.94})
    if args.deepgemm:
        # Reserve room for the packed projections and symmetric buffer after loading.
        limits = {"max_model_len": 8193, "max_num_seqs": 1, "gpu_memory_utilization": 0.94,
                  "num_gpu_blocks_override": 2304}
    llm = LLM(
        model=str(args.model), trust_remote_code=True, skip_tokenizer_init=True,
        load_format="dummy", dtype="bfloat16", tensor_parallel_size=args.tp,
        data_parallel_size=dp, data_parallel_size_local=dp,
        distributed_executor_backend="external_launcher",
        enable_expert_parallel=True, all2all_backend="allgather_reducescatter",
        moe_backend="triton", fa3_sink_mode="unfused", enforce_eager=True,
        hf_overrides={"enable_isa_compile": False, "m2_kernel_optimizations": ["ubiq_kernel"],
                      "isa_indexcache": int(not smaller_tp)},
        block_size=16, max_num_batched_tokens=8192, enable_prefix_caching=False,
        async_scheduling=False, seed=0, disable_log_stats=True, **limits,
    )
    inventory, = llm.collective_rpc(install_hooks)
    if args.deepgemm:
        import profile_deepgemm_moe

        packed, = llm.collective_rpc(profile_deepgemm_moe.install)
        inventory.update(packed)
    assert inventory["sp_threshold"] == (3072 if smaller_tp else 5120)
    assert inventory["layers"] == 88
    engine = llm.llm_engine
    core = engine.engine_core.engine_core
    observed = []
    original = core.scheduler.update_from_output

    def observe(scheduled, output):
        observed.append(list(scheduled.num_scheduled_tokens.values()))
        return original(scheduled, output)

    core.scheduler.update_from_output = observe
    rng = random.Random(rank // args.tp)
    ids = [rng.randrange(1, engine.model_config.hf_config.vocab_size) for _ in range(8192)]
    params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False)
    rows = []
    for phase, repeat in (("warmup", 3), ("unprofiled", 7), ("profiled", 3)):
        if phase == "profiled":
            llm.collective_rpc(start_trace, args=(args.deepgemm,))
        for index in range(repeat):
            torch.distributed.barrier(device_ids=[torch.cuda.current_device()])
            request_id = f"{phase}-{index}"
            engine.add_request(request_id, {"prompt_token_ids": ids}, params)
            observed.clear()
            begin = time.perf_counter_ns()
            outputs = engine.step()
            elapsed_ms = (time.perf_counter_ns() - begin) / 1e6
            assert observed == [[8192]] and not engine.has_unfinished_requests(), observed
            result, = outputs
            completion, = result.outputs
            assert result.finished and len(completion.token_ids) == 1
            rows.append({"phase": phase, "index": index, "engine_step_ms": elapsed_ms,
                         "scheduled_tokens": observed[0], "token_id": completion.token_ids[0]})
    llm.collective_rpc(stop_trace)
    counter, = llm.collective_rpc(sp_count)
    assert counter == (len(rows) if args.mode == "sp" else 0), (args.mode, rank, counter)
    if args.deepgemm:
        calls, = llm.collective_rpc(profile_deepgemm_moe.calls)
        assert calls == [len(rows)] * inventory["moe_layers"], (rank, calls)
        inventory["deepgemm_calls_per_layer"] = len(rows)
    args.output.mkdir(exist_ok=True)
    record = {"mode": args.mode, "tp": args.tp, "dp": dp, "replica": rank // args.tp,
              "inventory": inventory, "sp_forwards": counter,
              "prompt_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
              "samples": rows}
    (args.output / f"rank-{rank}.json").write_text(json.dumps(record, indent=2) + "\n")
    torch.distributed.barrier(device_ids=[torch.cuda.current_device()])
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
