Compares Voxt's two speech engines, MLX and ExecuTorch, on your NVIDIA GPU
===========================================================================

You need a GeForce RTX 20 series card or newer (compute capability 7.5), a driver for CUDA 13 (580 or newer), about 6 GB of free GPU memory and 15 GB of disk space.

Windows: double-click asr-compare.cmd, or run asr-compare.exe in a terminal.
Linux:   ./asr-compare

It downloads the models, starts each engine by itself and plays 20 short recordings and two long ones to it, 8 times faster than real time. No Python and no CUDA Toolkit is needed. After the downloads it takes 15 to 20 minutes; MLX compiles its kernels at its first start, which takes minutes and looks like nothing happens.

At the end it prints a table: please paste it into https://github.com/sgl-project/sglang-omni/pull/6124.

"Stop to text" is what you would wait for after you stop speaking. "Recognized at once" is a whole recording that was not heard before.

Options:
  --models qwen-0.6b,qwen-1.7b,moss   fewer models, if you have less time or disk space
  --speed 4                           slower playback, if your GPU cannot keep up
  --data DIR                          another folder for the models and results

Everything is in this folder (the models too), so delete it when you are done. servers.log has the servers' messages if something fails. The programs are built by .github/workflows/asr-compare-*.yaml in https://github.com/XXXXRT666/sglang-omni, branch executorch-asr-binaries, and are not signed: Windows may ask before it runs them.
