# Strix Halo notes

Measurements and write-ups from a Framework Desktop (AMD Ryzen AI Max+ 395, "Strix Halo") used as a headless home inference server. Each post compares engines, builds or models on the same machine, with the same client, so the numbers can be compared with each other.

## Posts

| Date | Post | Topics |
|---|---|---|
| 2026-12-14 | [Cohere Transcribe 2.0: the best local French transcriber I have measured](posts/2026-12-14-cohere-transcribe-2.md) | Cohere Transcribe 2.0 on ROCm (transformers), FLEURS fr WER, silence, a 39-min meeting in 13 s, vs whisper, Nemotron 3.5 Transcribe, MAI-Transcribe-2 |
| 2026-12-05 | [Qwen4-35B-A3B: which build, how to turn thinking off, how fast](posts/2026-12-05-qwen4-35b-a3b.md) | Qwen4-35B-A3B, llama.cpp b13006, MTP, DFlash2, Gufo 0.40, Halogen 0.22 and 0.23 (now my default), `reasoning_effort` traps, vs Ornith 1.5 and Flash-Next on Halogen |
| 2026-11-26 | [AMD Loom vs llama.cpp Vulkan: twice the prefill, no faster decode](posts/2026-11-26-loom-vs-llamacpp.md) | Loom 0.2.0, llama.cpp b11344, DFlash and MTP drafts, Ornith 1.5 35B |
| 2026-11-24 | [Local French text-to-speech: which models can read a number?](posts/2026-11-24-french-tts-numbers.md) | Phonon, ZONOS3-Mini, Qwen3-TTS, Fish S2 Pro, Piper, Pocket TTS, NeuTTS, MOSS-TTS, whisper as a referee |
| 2026-11-24 | [Strix Halo inference engines, measured on one box](posts/2026-11-24-inference-engines-compared.md) | Halogen, hipEngine, AMD HRX, llama.cpp Vulkan, Inkling 2 Mini, Gemma 4, benchmarking traps |

## The machine

- Framework Desktop, Ryzen AI Max+ 395, Radeon 8060S (gfx1151, RDNA 3.5, 40 CUs)
- 128 GB LPDDR5x unified memory
- BIOS iGPU carve-out at the minimum (512 MB); the GPU borrows up to 100 GiB of system memory through GTT, set with the kernel parameter `ttm.pages_limit=26214400`
- Fedora 44, headless
- llama.cpp Vulkan official releases as the baseline, served through llama-swap

## How the numbers are taken

- Speeds are in tokens per second (t/s). "Prefill" is prompt processing, "decode" is generation.
- Every A/B comparison is run in both orders, because the first model loaded reads from disk and the next ones from a warm page cache.
- GPU load (`gpu_busy_percent`) is checked before and after a run; a number taken while something else computes on the GPU is thrown away.
- When a table says "same client", the numbers come from one HTTP client (streaming, greedy decoding, a nonce in each prompt to defeat prompt caches), which is what an application sees, rather than from each engine's own benchmark tool.
- Quality checks use my own workloads (tool-calling agents, JSON extraction, French text). They are described but not published, because they replay private requests.

## Benchmark scripts

The speed scripts are in [bench/](bench/): one HTTP client for any OpenAI-compatible server, and a llama-bench wrapper that runs two builds in both orders. MIT licence.

## Issues welcome

If a number looks wrong, if you get different results on the same hardware, or if you would like a model or an engine measured, open an issue.

## License

Text and tables in the posts are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): reuse them freely, with a link back.
