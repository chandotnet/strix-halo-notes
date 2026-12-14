# Cohere Transcribe 2.0 on Strix Halo: the best local French transcriber I have measured, and a 39-minute meeting in 13 seconds

*14 December 2026, from measurements taken on 8 December. Same box as the [inference engines post](2026-11-24-inference-engines-compared.md).*

Cohere released [Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) on 7 December: 2B parameters, a FastConformer encoder with a small Transformer decoder, 14 languages including French, word timestamps, Apache 2.0. There is no ROCm build anywhere in the release. It runs fine on the Radeon 8060S with plain transformers on PyTorch ROCm, once you get past two traps.

**Short version:** on French it makes as few errors as Microsoft's MAI-Transcribe-2 in the cloud, invents nothing on silence, and reads a 39-minute meeting in 13 s, 16 times faster than Nemotron 3.5 Transcribe on the same box. It has no speaker labels and no word list or prompt, so proper nouns come out spelled by ear, and a long recording takes 17 to 18 GiB of system memory.

## Setup

- Framework Desktop, Ryzen AI Max+ 395, Radeon 8060S (gfx1151), 128 GB, Fedora 44, 512 MB carve-out, 100 GiB GTT
- Python 3.12 venv, `torch 2.13.0+rocm7.2`, transformers from the main branch (5.28.0.dev0), BF16 weights (4.3 GB)
- Language forced to `fr`. Each short clip read twice, only the second run counted (MIOpen searches its kernels on the first one).
- The box was running its usual resident services; the long-recording test was also run with an LLM writing on the GPU at the same time.

## Two traps on ROCm

1. **`torchaudio` from PyPI is a CUDA build**, and the processor imports it (for word alignment). There is no `torchaudio 2.13` for ROCm; `torchaudio==2.11.0+rocm7.2` from the PyTorch index loads fine with torch 2.13.
2. **transformers main applies Hub kernels by default** (a Triton RMSNorm), and Triton wants a C compiler, which my box does not have. Uninstalling `kernels` is not enough (the load fails). Pass `use_kernels=False`.

```python
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

name = "CohereLabs/cohere-transcribe-2.0"
proc = AutoProcessor.from_pretrained(name)
model = AutoModelForSpeechSeq2Seq.from_pretrained(name, device_map="auto", use_kernels=False)

inputs = proc.apply_transcription_request("clip.wav", language="fr").to(model.device, dtype=model.dtype)
with torch.inference_mode():
    out = model.generate(**inputs)
text = proc.decode(out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
```

Force the language for clips under about 4 seconds: the model card says detection needs more audio. On my longer clips, detection picked `fr` every time and cost nothing.

## Accuracy

Word error rate with the same normalization and the same script for every model (lenient on numbers and punctuation, which is why Cohere scores better here than the 2.73% on its own card). FLEURS is 50 French clips; the silence set is digital zeros and low-level pink noise.

| | whisper large-v3-turbo | Nemotron 3.5 Transcribe | MAI-Transcribe-2 (cloud) | **Cohere Transcribe 2.0** |
|---|---:|---:|---:|---:|
| FLEURS fr, WER | 5.2% | 3.0% | 1.8% | **1.8%** |
| Words invented on silence | 5 | 0 | 0 | **0** |
| Real time, 3 to 15 s clips | 27x | 2.5x | 19x (network) | 24x |

- **As good as the cloud model on French**, 1.7 times fewer errors than Nemotron and almost 3 times fewer than whisper. The only FLEURS clip with 3 or more errors is full of numbers written out ("sept mille" for "7 000"), a normalization issue.
- **Nothing on silence**, like Nemotron and MAI. whisper needs a voice activity detector in front of it.
- `clean` mode (instead of the default `verbatim`) changed nothing on these sets.
- **Proper nouns are the weak point.** With no way to pass a word list or a prompt, it writes unknown names by ear. On a made-up meeting full of company and people names, it missed 7 of them, as many as MAI without its word list (whisper with a prompt: 4). A fuzzy replacement against the name list afterwards brought it down to 2 (Nemotron with the names in its prompt: 1). Use a window of exactly the name's word count and a similarity of 0.8 or more: looser settings ate neighbouring words.

## Speed and memory

A 180-second French phone call from the public Simsamu set (simulated medical calls) took **1.96 s** (92 times real time), where Nemotron takes 21.7 s.

A whole [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) meeting (38.9 minutes, four English speakers) in one call:

| Run | Time | Real time | System memory taken |
|---|---:|---:|---:|
| Very first run (MIOpen kernel search) | 76.4 s | 31x | 13.1 GiB |
| New process, kernels cached on disk | 12.6 s | 186x | 12.2 GiB |
| **Warm, idle box** | **13.0 s** | **179x** | 17.2 GiB |
| **Warm, LLM generating on the GPU at the same time** | **16.6 s** | **141x** | 18.3 GiB |
| With word timestamps, in 5-minute chunks | 221.7 s | 10.5x | |
| *Nemotron 3.5 Transcribe, idle box* | *212 s* | *11x* | |
| *MAI-Transcribe-2, cloud, 75 MB upload included* | *15.1 s* | *155x* | |

- **About 20 seconds per hour of meeting**, as fast as the cloud. Sharing the GPU with an LLM cost only 28%.
- **It does not drop out:** 700 to 990 words per 5-minute slice to the end. Without a reference transcript, I compared it with MAI's output: Cohere differs from it by 8.2%, Nemotron by 12.4%.
- **Memory grows with the recording:** about 5 GiB for a short clip, 17 to 18 GiB of system memory for the 39-minute meeting (11.8 GiB GPU peak, in GTT). Word timestamps over the whole recording at once pushed available memory under 8 GiB before my guard stopped it. In 5-minute chunks it stays safe, but it is 17 times slower than plain transcription.

## Verdict

The most accurate and the fastest local transcriber I have measured for French, in a 4.3 GB Apache 2.0 model. I did not put it in service, for reasons specific to my setup:

- **For my voice assistant,** on my own household commands it was no better than whisper with a prompt, which I already run behind a voice activity detector. It would add 5 GiB of resident PyTorch and could not take the prompt that fixes names.
- **For meeting transcripts,** Nemotron 3.5 Transcribe labels speakers in the same pass and takes a list of names, and at 11 times real time it is fast enough for a transcript after the meeting. Cohere would need a separate speaker model and 17 to 18 GiB per meeting.

If you need fast, accurate French transcription without speakers, and can fix names afterwards, it is the one to try first. I would come back to it for live meeting transcription, or if a later version accepts a word list or labels speakers.

*Note: French is my first language. This post was written in English with the help of an LLM, from my own benchmark notes. All measurements are mine, and I reviewed the text before posting.*

Questions, corrections or a model you would like measured: open an issue on this repository.
