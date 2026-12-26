"""Generate a JSON list of [prompt, candidates] pairs with the local checkpoint."""
import argparse
import json
import math
import re
from pathlib import Path

if __package__:
    from .utils import read_lines, atomic_write, ensure_distinct_output
    from .science_tokens import SCIENCE_TOKENS
else:
    from utils import read_lines, atomic_write, ensure_distinct_output
    from science_tokens import SCIENCE_TOKENS

MOLECULE_TOKENS = frozenset(SCIENCE_TOKENS)


def release_completed(model, version):
    """vLLM 0.7.3 V0 retains finished parallel requests (upstream PR 16472).

    Only called on this generator's dedicated, synchronous offline engine.
    """
    if version != "0.7.3":
        return
    engine = model.llm_engine
    groups = getattr(engine, "seq_id_to_seq_group", None)
    if not groups:
        return
    if engine.has_unfinished_requests():
        raise RuntimeError("Unexpected live requests on the offline engine.")
    for key, group in groups.items():
        if (group.streaming or not group.output_produced or group.to_be_finished
                or key not in group.finished_reqs or not group.finished_reqs[key].is_finished()):
            raise RuntimeError("Parallel output not finalized.")
    groups.clear()


def validate_sampling(count, batch, length, temperature, top_p):
    if any(type(v) is not int or v < 1 for v in (count, batch, length)):
        raise ValueError("Sample count, sample batch size and max_new_tokens must be positive integers.")
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Require finite temperature >= 0 and 0 < top_p <= 1.")
    if temperature == 0 and count != 1:
        raise ValueError("Greedy decoding requires sample_count=1.")


class GEMGenGenerator:
    def __init__(self, tokenizer_path="", ckpt_path="", tensor_parallel_size=1,
                 pipeline_parallel_size=1, gpu_memory_utilization=0.8, seed=0):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Generation requires a CUDA GPU.")
        if not 0 < gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1].")
        if (min(tensor_parallel_size, pipeline_parallel_size) < 1
                or tensor_parallel_size * pipeline_parallel_size > torch.cuda.device_count()):
            raise ValueError("Requested parallelism exceeds available devices.")
        if not (Path(ckpt_path) / "model.safetensors").is_file():
            raise FileNotFoundError(f"Missing local model.safetensors in {ckpt_path}")
        if not Path(tokenizer_path).is_dir():
            raise FileNotFoundError(tokenizer_path)
        from vllm import LLM
        if __package__:
            from .dataset import get_tokenizer
        else:
            from dataset import get_tokenizer

        self.tokenizer = get_tokenizer(tokenizer_path)
        self.model = LLM(
            model=str(ckpt_path), tokenizer=str(tokenizer_path), seed=seed,
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
        )

    def decode_and_process(self, token_ids):
        text = self.tokenizer.decode(token_ids).split(self.tokenizer.eos_token, 1)[0].strip()
        if not text.startswith("<mol>") or not text.endswith("</mol>"):
            return "Error" + text
        inner = text[5:-6]
        tokens = re.findall(r"<m>[^<]+", inner)
        if not tokens or "".join(tokens) != inner or any(t not in MOLECULE_TOKENS for t in tokens):
            return "Error" + text
        return inner.replace("<m>", "")

    def chat_batch(self, input_list, *, max_new_tokens=512, temperature=1.0,
                   top_p=0.95, sample_count=3, sample_batch_size=10):
        validate_sampling(sample_count, sample_batch_size, max_new_tokens, temperature, top_p)
        if not input_list or any(not isinstance(x, str) or not x.strip() for x in input_list):
            raise ValueError("Provide nonempty prompts.")
        import vllm
        prompts = []
        for i, line in enumerate(input_list, 1):
            clean = line.replace("<enter>", "\n").strip()
            ids = self.tokenizer(f"Instruction: {clean}\n\n\nResponse:")["input_ids"]
            if len(ids) + max_new_tokens > self.model.llm_engine.model_config.max_model_len:
                raise ValueError(f"Prompt {i} plus output budget exceeds the model context.")
            prompts.append({"prompt_token_ids": ids})
        results = [[] for _ in prompts]
        for offset in range(0, sample_count, sample_batch_size):
            size = min(sample_count - offset, sample_batch_size)
            params = vllm.SamplingParams(n=size, temperature=temperature, top_p=top_p,
                                         max_tokens=max_new_tokens, detokenize=False)
            outputs = self.model.generate(prompts, sampling_params=params, use_tqdm=False)
            for i, (prompt, response) in enumerate(zip(prompts, outputs, strict=True)):
                if (not response.finished or len(response.outputs) != size
                        or list(response.prompt_token_ids) != prompt["prompt_token_ids"]):
                    raise RuntimeError(f"Incomplete or misaligned output for prompt {i+1}.")
                for out in response.outputs:
                    if out.finish_reason not in ("stop", "length"):
                        raise RuntimeError(f"Generation failed for prompt {i+1}: {out.finish_reason}")
                    results[i].append(self.decode_and_process(out.token_ids))
            release_completed(self.model, vllm.__version__)
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer_path", required=True)
    parser.add_argument("--ckpt_path", required=True)
    parser.add_argument("--input_file", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--pipeline_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.8)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--sample_count", type=int, default=10)
    parser.add_argument("--sample_batch_size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    ensure_distinct_output(args.output_file, args.input_file)
    inputs = read_lines(args.input_file)
    if not inputs:
        parser.error("Input file has no prompts.")
    validate_sampling(args.sample_count, args.sample_batch_size, args.max_new_tokens,
                      args.temperature, args.top_p)
    gen = GEMGenGenerator(
        tokenizer_path=args.tokenizer_path, ckpt_path=args.ckpt_path,
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed,
    )
    outputs = gen.chat_batch(inputs, max_new_tokens=args.max_new_tokens,
                             temperature=args.temperature, top_p=args.top_p,
                             sample_count=args.sample_count, sample_batch_size=args.sample_batch_size)
    data = list(zip(inputs, outputs, strict=True))
    atomic_write(args.output_file, lambda path: path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"))
    print(f"Saved {len(outputs)} prompt records to {args.output_file}")


if __name__ == "__main__":
    main()
