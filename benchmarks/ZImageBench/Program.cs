// Z-Image end-to-end smoke test + correctness harness.
//
// Modes:
//   generate <checkpointDir> "<prompt>" <out.png> [te.gguf] [steps] [w] [h] [seed]
//          Full text-to-image. te.gguf = Qwen3-4B GGUF (or set TS_ZIMAGE_TE). Saves a PNG.
//   te-verify <te.gguf> "<prompt>" [out.bin]
//          Encode the prompt with the Qwen3 text encoder (hidden_states[-2]) and dump [seq,2560]
//          to out.bin, plus print seq + a few sample values, for diffing against the Python repo.
//   dit-forward <checkpointDir> <latent.bin> <embed.bin> <tNorm> [out.bin]
//          Single DiT forward on a dumped latent (16,1,Hl,Wl) + caption embed (seq,2560) + scalar
//          normalized timestep; dump the [16,1,Hl,Wl] output for parity diffing.
//
// Backend selection:
//   TS_ZIMAGE_BACKEND = "cpu" | "cuda"   (DiT/VAE allocator)
//   TS_ZIMAGE_TE_BACKEND = "ggml_cuda" | "ggml_cpu" | "cuda" | "cpu"   (Qwen3 text encoder)
using System;
using System.Diagnostics;
using System.IO;
using TensorSharp;
using TensorSharp.Cuda;
using TensorSharp.Cpu;
using TensorSharp.Models;
using TensorSharp.Models.QwenImage;
using TensorSharp.Models.ZImage;
using TensorSharp.Runtime;

internal static class Program
{
    private static int Main(string[] args)
    {
        if (args.Length == 0) { Usage(); return 1; }
        try
        {
            switch (args[0])
            {
                case "te-verify": return TeVerify(args);
                case "dit-forward": return DitForward(args);
                case "vae-decode": return VaeDecode(args);
                case "dit-load": return DitLoad(args);
                case "generate-gguf": return GenerateGguf(args);
                case "ops-verify": return OpsVerify(args);
                default: Usage(); return 1;
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"ERROR: {ex}");
            return 3;
        }
    }

    private static void Usage()
    {
        Console.WriteLine("ZImageBench <mode> ...");
        Console.WriteLine("  generate <checkpointDir> \"<prompt>\" <out.png> [te.gguf] [steps] [w] [h] [seed]");
        Console.WriteLine("  te-verify <te.gguf> \"<prompt>\" [out.bin]");
        Console.WriteLine("  dit-forward <checkpointDir> <latent.bin> <embed.bin> <tNorm> [out.bin]");
        Console.WriteLine("  vae-decode <vae.safetensors> <out.png> [Hl] [Wl] [seed]   (decodes a random [1,16,Hl,Wl] latent)");
        Console.WriteLine("  dit-load <dit.gguf>   (load ComfyUI DiT GGUF via key/QKV remapping; build ZImageDiT, single forward on random latent)");
        Console.WriteLine("  generate-gguf <dit.gguf> <vae.safetensors> <te.gguf> \"<prompt>\" <out.png> [steps] [w] [h] [seed]");
        Console.WriteLine("  ops-verify [cpu|cuda]   (standalone correctness checks for new Z-Image CUDA/Core ops)");
        Console.WriteLine("env: TS_ZIMAGE_BACKEND=cpu|cuda  TS_ZIMAGE_TE_BACKEND=ggml_cuda|ggml_cpu|cuda|cpu");
    }

    private static IAllocator CreateDiagAllocator()
    {
        string b = (Environment.GetEnvironmentVariable("TS_ZIMAGE_BACKEND") ?? "cpu").ToLowerInvariant();
        if (b == "cuda")
        {
            TensorSharp.GGML.GgmlBasicOps.EnsureBackendAvailable(TensorSharp.GGML.GgmlBackendType.Cuda);
            return new CudaAllocator(0);
        }
        return new CpuAllocator(BlasEnum.DotNet);
    }

    private static BackendType GgmlCudaBackend()
    {
        string b = (Environment.GetEnvironmentVariable("TS_ZIMAGE_DIT_BACKEND") ?? "ggml_cuda").ToLowerInvariant();
        return b switch
        {
            "ggml_cpu" => BackendType.GgmlCpu,
            "ggml_cuda" => BackendType.GgmlCuda,
            "cuda" => BackendType.Cuda,
            _ => BackendType.GgmlCuda,
        };
    }

    private static BackendType TeBackend()
    {
        return (Environment.GetEnvironmentVariable("TS_ZIMAGE_TE_BACKEND") ?? "ggml_cuda").ToLowerInvariant() switch
        {
            "ggml_cuda" => BackendType.GgmlCuda,
            "ggml_cpu" => BackendType.GgmlCpu,
            "cuda" => BackendType.Cuda,
            _ => BackendType.Cpu,
        };
    }


    // ---------- te-verify ----------
    private static int TeVerify(string[] args)
    {
        string teGguf = args.Length > 1 ? args[1] : throw new ArgumentException("te.gguf required");
        string prompt = args.Length > 2 ? args[2] : "a cute cat";
        string outBin = args.Length > 3 ? args[3] : "te_embed.bin";

        var sw = Stopwatch.StartNew();
        using var te = new Qwen3Model(teGguf, TeBackend());
        Console.WriteLine($"TE loaded: hidden={te.Config.HiddenSize}, layers={te.Config.NumLayers} in {sw.ElapsedMilliseconds} ms");

        string templated = ZImagePrompt.Build(prompt);
        int[] tokens = te.Tokenizer.Encode(templated, addSpecial: false).ToArray();
        Console.WriteLine($"prompt tokens: {tokens.Length}");

        sw.Restart();
        float[] emb = te.EncodeHidden(tokens);
        Console.WriteLine($"EncodeHidden [{tokens.Length}, {te.Config.HiddenSize}] in {sw.ElapsedMilliseconds} ms");

        // sample values + dump
        Console.Write("first 6: ");
        for (int i = 0; i < 6; i++) Console.Write($"{emb[i]:G6} ");
        Console.WriteLine();
        if (te.Config.HiddenSize != ZImageDiT.CapFeatDim)
            Console.WriteLine($"WARNING: hidden {te.Config.HiddenSize} != cap_feat_dim {ZImageDiT.CapFeatDim}");

        WriteFloats(outBin, emb);
        Console.WriteLine($"SAVED: {outBin} ({emb.Length * 4} bytes, [{tokens.Length}, {te.Config.HiddenSize}])");
        return 0;
    }

    // ---------- dit-forward ----------
    private static int DitForward(string[] args)
    {
        string checkpointDir = args.Length > 1 ? args[1] : ".";
        string latentBin = args.Length > 2 ? args[2] : "latent.bin";
        string embedBin = args.Length > 3 ? args[3] : "te_embed.bin";
        float tNorm = args.Length > 4 ? float.Parse(args[4]) : 0.5f;
        string outBin = args.Length > 5 ? args[5] : "dit_out.bin";

        var allocator = CreateDiagAllocator();
        using var ditStore = SafetensorsModel.Open(Path.Combine(checkpointDir, "transformer"));
        using var dit = new ZImageDiT(checkpointDir, GgmlCudaBackend());

        float[] latent = ReadFloats(latentBin);
        float[] embed = ReadFloats(embedBin);
        int capFeat = ZImageDiT.CapFeatDim;
        if (embed.Length % capFeat != 0) throw new ArgumentException($"embed length {embed.Length} not divisible by {capFeat}");
        int capSeq = embed.Length / capFeat;
        Console.WriteLine($"latent={latent.Length} embed=[{capSeq},{capFeat}] tNorm={tNorm}");

        // latent shape (16, 1, Hl, Wl): 16 = InChannels. Solve Hl*Wl = latent/(16*1).
        int hw = latent.Length / (ZImageDiT.InChannels * 1);
        int hLat = (int)Math.Sqrt(hw);
        if (hLat * hLat != hw) throw new ArgumentException($"latent Hl*Wl={hw} is not a perfect square; specify dims explicitly");
        int wLat = hLat;
        Console.WriteLine($"inferred latent spatial: {hLat}x{wLat}");

        var sw = Stopwatch.StartNew();
        float[] output = dit.Forward(latent, hLat, wLat, tNorm, embed, capSeq);
        Console.WriteLine($"DiT forward in {sw.ElapsedMilliseconds} ms, out={output.Length}");

        WriteFloats(outBin, output);
        Console.Write("first 6 out: ");
        for (int i = 0; i < 6; i++) Console.Write($"{output[i]:G6} ");
        Console.WriteLine();
        Console.WriteLine($"SAVED: {outBin}");
        return 0;
    }

    // ---------- vae-decode ----------
    // Loads a ComfyUI/raw-SD AutoencoderKL .safetensors via the key-remapping store, decodes a random
    // [1,16,Hl,Wl] latent, saves a PNG. Verifies the VAE path + the ComfyUI key mapping end-to-end.
    private static int VaeDecode(string[] args)
    {
        string vaePath = args.Length > 1 ? args[1] : throw new ArgumentException("vae.safetensors required");
        string outPng = args.Length > 2 ? args[2] : "vae_out.png";
        int hLat = args.Length > 3 ? int.Parse(args[3]) : 64;   // latent spatial; 64 -> 1024x1024 image
        int wLat = args.Length > 4 ? int.Parse(args[4]) : 64;
        long seed = args.Length > 5 ? long.Parse(args[5]) : 42;

        var allocator = CreateDiagAllocator();
        var sw = Stopwatch.StartNew();
        using var store = SafetensorsModel.Open(vaePath);
        var comfyStore = new ComfyVaeWeightStore(store);
        var weights = ZImageWeights.Load(comfyStore);
        using var vae = new ZImageVae(allocator, weights);
        Console.WriteLine($"VAE loaded (latent_ch={vae.LatentChannels}) in {sw.ElapsedMilliseconds} ms");

        // random latent [1, 16, Hl, Wl], normalized as the pipeline does: randn / scaling + shift
        float[] latent = new float[vae.LatentChannels * hLat * wLat];
        TensorSharp.Models.ZImage.GaussianRng.FillStandardNormal(latent, seed);
        for (int i = 0; i < latent.Length; i++) latent[i] = latent[i] / 0.18215f + 0f;

        using Tensor z = ToTensor(allocator, latent, 1, vae.LatentChannels, hLat, wLat);
        sw.Restart();
        Tensor img = vae.Decode(z);   // [1,3,H,W]
        Console.WriteLine($"VAE decode -> [{img.Sizes[0]},{img.Sizes[1]},{img.Sizes[2]},{img.Sizes[3]}] in {sw.ElapsedMilliseconds} ms");

        // (x/2+0.5) clamp -> RgbImage
        int c = (int)img.Sizes[1], h = (int)img.Sizes[2], w = (int)img.Sizes[3];
        float[] chw = new float[c * h * w];
        unsafe
        {
            float* p = TensorComputePrimitives.GetFloatPointer(img);
            for (int i = 0; i < chw.Length; i++)
            {
                float v = p[i] / 2f + 0.5f;
                if (v < 0f) v = 0f; else if (v > 1f) v = 1f;
                chw[i] = v;
            }
        }
        var rgb = RgbImage.FromPlanarChw(w, h, chw);
        ImageIO.SavePng(outPng, rgb);
        Console.WriteLine($"SAVED: {outPng} ({w}x{h})");
        return 0;
    }

    // ---------- dit-load ----------
    // Loads a ComfyUI/lumina2 Z-Image DiT GGUF via ComfyDiTWeightStore (key rename + transpose + QKV split),
    // builds a ZImageDiT, and runs a single forward on a random latent + a prompt embedding (from te.gguf if
    // given, else a zero embed). Verifies the GGUF weight mapping produces a runnable DiT.
    private static int DitLoad(string[] args)
    {
        string ditGguf = args.Length > 1 ? args[1] : throw new ArgumentException("dit.gguf required");
        string teGguf = args.Length > 2 ? args[2] : null;
        if (teGguf == "none" || teGguf == ".") teGguf = null;       // optional, for a real prompt embed
        string prompt = args.Length > 3 ? args[3] : "a cute cat";
        float tNorm = args.Length > 4 ? float.Parse(args[4]) : 0.5f;
        int hLat = args.Length > 5 ? int.Parse(args[5]) : 64;
        int wLat = args.Length > 6 ? int.Parse(args[6]) : 64;
        long seed = args.Length > 7 ? long.Parse(args[7]) : 42;

        var allocator = CreateDiagAllocator();
        var sw = Stopwatch.StartNew();
        using var dit = new ZImageDiT(ditGguf, TeBackend());
        Console.WriteLine($"DiT loaded from GGUF in {sw.ElapsedMilliseconds} ms");

        // prompt embed
        float[] embed; int capSeq;
        if (teGguf != null)
        {
            using var te = new Qwen3Model(teGguf, TeBackend());
            int[] tokens = te.Tokenizer.Encode(ZImagePrompt.Build(prompt), addSpecial: false).ToArray();
            embed = te.EncodeHidden(tokens); capSeq = tokens.Length;
            Console.WriteLine($"TE: [{capSeq},{ZImageDiT.CapFeatDim}]");
        }
        else
        {
            embed = new float[ZImageDiT.CapFeatDim * 16]; capSeq = 16;
        }

        float[] latent = new float[ZImageDiT.InChannels * 1 * hLat * wLat];
        TensorSharp.Models.ZImage.GaussianRng.FillStandardNormal(latent, seed);

        sw.Restart();
        float[] output = dit.Forward(latent, hLat, wLat, tNorm, embed, capSeq);
        Console.WriteLine($"DiT forward {hLat}x{wLat} in {sw.ElapsedMilliseconds} ms; out[0..3]={output[0]:G4} {output[1]:G4} {output[2]:G4}; anyNaN={float.IsNaN(output[0])}");
        return 0;
    }

    // ---------- generate-gguf ----------
    // End-to-end text-to-image with ComfyUI weights: DiT from GGUF, VAE from ComfyUI safetensors, TE from GGUF.
    private static int GenerateGguf(string[] args)
    {
        string ditGguf = args.Length > 1 ? args[1] : throw new ArgumentException("dit.gguf required");
        string vaePath = args.Length > 2 ? args[2] : throw new ArgumentException("vae.safetensors required");
        string teGguf = args.Length > 3 ? args[3] : throw new ArgumentException("te.gguf required");
        string prompt = args.Length > 4 ? args[4] : "a cute cat";
        string outPng = args.Length > 5 ? args[5] : "zimage_out.png";
        int steps = args.Length > 6 ? int.Parse(args[6]) : 8;
        int w = args.Length > 7 ? int.Parse(args[7]) : 1024;
        int h = args.Length > 8 ? int.Parse(args[8]) : 1024;
        long seed = args.Length > 9 ? long.Parse(args[9]) : 42;

        var allocator = CreateDiagAllocator();
        var sw = Stopwatch.StartNew();

        // DiT from GGUF (ModelBase + LinearForward)
        var dit = new ZImageDiT(ditGguf, GgmlCudaBackend());
        // VAE from ComfyUI safetensors (key-remapped)
        var vaeStore = SafetensorsModel.Open(vaePath);
        var vaeWeights = ZImageWeights.Load(new ComfyVaeWeightStore(vaeStore));
        var vae = new ZImageVae(allocator, vaeWeights);
        // TE
        var te = new Qwen3Model(teGguf, TeBackend());
        Console.WriteLine($"all loaded in {sw.ElapsedMilliseconds} ms");

        using (dit) using (vae) using (te)
        {
            var pipe = new ZImagePipeline(allocator, dit, vae, te);
            var p = new ZImageParams { Prompt = prompt, Steps = steps, Width = w, Height = h, Seed = seed, GuidanceScale = 0f };
            p.OnStep = (s, total) => { if (s == 1 || s == total) Console.WriteLine($"  step {s}/{total}"); };
            sw.Restart();
            var img = pipe.Generate(p);
            Console.WriteLine($"generated {w}x{h} in {sw.ElapsedMilliseconds} ms");
            ImageIO.SavePng(outPng, img);
            Console.WriteLine($"SAVED: {outPng}");
        }
        return 0;
    }

    // ---------- ops-verify ----------
    // Standalone correctness coverage for the Core op registrations and their CUDA kernels used by Z-Image.
    private static int OpsVerify(string[] args)
    {
        string backend = args.Length > 1
            ? args[1].ToLowerInvariant()
            : (Environment.GetEnvironmentVariable("TS_ZIMAGE_BACKEND") ?? "cpu").ToLowerInvariant();
        bool runCuda = backend == "cuda";

        Console.WriteLine($"ops-verify backend={backend}");
        var cpu = new CpuAllocator(BlasEnum.DotNet);
        VerifyRegisteredOps(cpu, "cpu", compareToReference: true);

        if (runCuda)
        {
            TensorSharp.GGML.GgmlBasicOps.EnsureBackendAvailable(TensorSharp.GGML.GgmlBackendType.Cuda);
            using var cuda = new CudaAllocator(0);
            VerifyRegisteredOps(cuda, "cuda", compareToReference: false);
            VerifyCudaFusedOps(cuda);
        }

        Console.WriteLine("ops-verify PASS");
        return 0;
    }

    private static void VerifyRegisteredOps(IAllocator allocator, string label, bool compareToReference)
    {
        float[] input = MakeSequence(1 * 2 * 3 * 4, scale: 0.1f, bias: -0.7f);
        float[] weight = MakeSequence(3 * 2 * 2 * 3, scale: 0.03f, bias: -0.25f);
        float[] bias = new[] { -0.2f, 0.05f, 0.3f };
        float[] gamma = new[] { 1.0f, 0.75f, -0.5f, 1.25f };
        float[] beta = new[] { 0.1f, -0.2f, 0.05f, 0.3f };

        using Tensor x = ToTensor(allocator, input, 1, 2, 3, 4);
        using Tensor w = ToTensor(allocator, weight, 3, 2, 2, 3);
        using Tensor b = ToTensor(allocator, bias, 3);

        using Tensor im2col = Ops.Im2col(null, x, 2, 3, 1, 2, 1, 1);
        using Tensor conv = Ops.Conv2d(null, x, w, b, strideH: 1, strideW: 2, padH: 1, padW: 1);
        using Tensor up = Ops.InterpolateNearest(null, x, 2, 3);

        float[] gnInput = MakeSequence(1 * 4 * 2 * 3, scale: 0.07f, bias: -0.6f);
        using Tensor gnX = ToTensor(allocator, gnInput, 1, 4, 2, 3);
        using Tensor g = ToTensor(allocator, gamma, 4);
        using Tensor be = ToTensor(allocator, beta, 4);
        using Tensor gn = Ops.GroupNorm(null, gnX, g, be, 2, 1e-5f);

        CheckClose($"{label}:im2col", ToArray(im2col), RefIm2col(input, 1, 2, 3, 4, 2, 3, 1, 2, 1, 1), 1e-5f);
        CheckClose($"{label}:conv2d", ToArray(conv), RefConv2d(input, weight, bias, 1, 2, 3, 4, 3, 2, 3, 1, 2, 1, 1), 2e-4f);
        CheckClose($"{label}:interpolate_nearest", ToArray(up), RefInterpolateNearest(input, 1, 2, 3, 4, 2, 3), 1e-6f);
        CheckClose($"{label}:groupnorm", ToArray(gn), RefGroupNorm(gnInput, gamma, beta, 1, 4, 2, 3, 2, 1e-5f), 2e-5f);

        if (compareToReference)
            Console.WriteLine($"{label}: registered Core ops match reference");
    }

    private static void VerifyCudaFusedOps(CudaAllocator allocator)
    {
        VerifyQkNormRope3Axis(allocator);
        VerifyVaeMidAttention(allocator);
        VerifyVaeMidAttentionNchw(allocator);
    }

    private static void VerifyQkNormRope3Axis(CudaAllocator allocator)
    {
        const int n = 3, heads = 2, headDim = 128;
        const int len0 = 4, len1 = 5, len2 = 6;
        float[] qkv = MakeSequence(n * heads * headDim, scale: 0.013f, bias: -0.8f);
        float[] weight = MakeSequence(headDim, scale: 0.004f, bias: 0.75f);
        float[] cos0 = MakeTrigTable(len0, 16, cosine: true);
        float[] sin0 = MakeTrigTable(len0, 16, cosine: false);
        float[] cos1 = MakeTrigTable(len1, 24, cosine: true);
        float[] sin1 = MakeTrigTable(len1, 24, cosine: false);
        float[] cos2 = MakeTrigTable(len2, 24, cosine: true);
        float[] sin2 = MakeTrigTable(len2, 24, cosine: false);
        int[] pos = { 0, 1, 2, 3, 4, 5, -1, 7, 2 };
        float[] expected = RefQkNormRope3Axis(qkv, weight, cos0, sin0, len0, cos1, sin1, len1, cos2, sin2, len2, pos, n, heads, headDim, 1e-6f);

        using Tensor qkvT = ToTensor(allocator, qkv, n, heads, headDim);
        using Tensor wT = ToTensor(allocator, weight, headDim);
        using Tensor c0 = ToTensor(allocator, cos0, len0, 16);
        using Tensor s0 = ToTensor(allocator, sin0, len0, 16);
        using Tensor c1 = ToTensor(allocator, cos1, len1, 24);
        using Tensor s1 = ToTensor(allocator, sin1, len1, 24);
        using Tensor c2 = ToTensor(allocator, cos2, len2, 24);
        using Tensor s2 = ToTensor(allocator, sin2, len2, 24);
        using Tensor posT = ToTensor(allocator, pos, n, 3);

        bool ok = CudaFusedOps.TryQkNormRope3axis(qkvT, wT, c0, s0, len0, c1, s1, len1, c2, s2, len2, posT, headDim, 1e-6f);
        if (!ok) throw new InvalidOperationException("cuda:qk_norm_rope_3axis kernel did not accept the test tensors");
        CheckClose("cuda:qk_norm_rope_3axis", ToArray(qkvT), expected, 3e-5f);
    }

    private static void VerifyVaeMidAttention(CudaAllocator allocator)
    {
        const int batch = 2, seq = 5, dim = 8;
        float[] q = MakeSequence(batch * seq * dim, scale: 0.017f, bias: -0.5f);
        float[] k = MakeSequence(batch * seq * dim, scale: -0.011f, bias: 0.4f);
        float[] v = MakeSequence(batch * seq * dim, scale: 0.019f, bias: -0.2f);
        float scale = 1f / MathF.Sqrt(dim);
        float[] expected = RefAttentionBsd(q, k, v, batch, seq, dim, scale);

        using Tensor qT = ToTensor(allocator, q, batch, seq, dim);
        using Tensor kT = ToTensor(allocator, k, batch, seq, dim);
        using Tensor vT = ToTensor(allocator, v, batch, seq, dim);
        using Tensor outT = new Tensor(allocator, DType.Float32, batch, seq, dim);

        bool ok = CudaFusedOps.TryVaeMidAttention(outT, qT, kT, vT, scale);
        if (!ok) throw new InvalidOperationException("cuda:vae_mid_attention kernel did not accept the test tensors");
        CheckClose("cuda:vae_mid_attention", ToArray(outT), expected, 3e-5f);
    }

    private static void VerifyVaeMidAttentionNchw(CudaAllocator allocator)
    {
        const int batch = 2, channels = 8, h = 2, w = 3;
        float[] q = MakeSequence(batch * channels * h * w, scale: 0.014f, bias: -0.35f);
        float[] k = MakeSequence(batch * channels * h * w, scale: -0.016f, bias: 0.25f);
        float[] v = MakeSequence(batch * channels * h * w, scale: 0.021f, bias: -0.1f);
        float scale = 1f / MathF.Sqrt(channels);
        float[] expected = RefAttentionNchw(q, k, v, batch, channels, h, w, scale);

        using Tensor qT = ToTensor(allocator, q, batch, channels, h, w);
        using Tensor kT = ToTensor(allocator, k, batch, channels, h, w);
        using Tensor vT = ToTensor(allocator, v, batch, channels, h, w);
        using Tensor outT = new Tensor(allocator, DType.Float32, batch, channels, h, w);

        bool ok = CudaFusedOps.TryVaeMidAttentionNchw(outT, qT, kT, vT, scale);
        if (!ok) throw new InvalidOperationException("cuda:vae_mid_attention_nchw kernel did not accept the test tensors");
        CheckClose("cuda:vae_mid_attention_nchw", ToArray(outT), expected, 3e-5f);
    }

    private static float[] RefIm2col(float[] input, int n, int c, int ih, int iw, int kH, int kW, int dH, int dW, int pH, int pW)
    {
        int oh = (ih + 2 * pH - kH) / dH + 1;
        int ow = (iw + 2 * pW - kW) / dW + 1;
        int rows = c * kH * kW;
        int cols = oh * ow;
        float[] result = new float[n * rows * cols];

        for (int bi = 0; bi < n; bi++)
            for (int ci = 0; ci < c; ci++)
                for (int ky = 0; ky < kH; ky++)
                    for (int kx = 0; kx < kW; kx++)
                    {
                        int row = (ci * kH + ky) * kW + kx;
                        for (int oy = 0; oy < oh; oy++)
                            for (int ox = 0; ox < ow; ox++)
                            {
                                int y = oy * dH - pH + ky;
                                int x = ox * dW - pW + kx;
                                int dst = ((bi * rows + row) * cols) + oy * ow + ox;
                                if ((uint)y < (uint)ih && (uint)x < (uint)iw)
                                    result[dst] = input[((bi * c + ci) * ih + y) * iw + x];
                            }
                    }

        return result;
    }

    private static float[] RefConv2d(float[] input, float[] weight, float[] bias, int n, int inCh, int ih, int iw, int outCh, int kH, int kW, int dH, int dW, int pH, int pW)
    {
        int oh = (ih + 2 * pH - kH) / dH + 1;
        int ow = (iw + 2 * pW - kW) / dW + 1;
        float[] result = new float[n * outCh * oh * ow];

        for (int bi = 0; bi < n; bi++)
            for (int oc = 0; oc < outCh; oc++)
                for (int oy = 0; oy < oh; oy++)
                    for (int ox = 0; ox < ow; ox++)
                    {
                        double acc = bias != null ? bias[oc] : 0.0;
                        for (int ic = 0; ic < inCh; ic++)
                            for (int ky = 0; ky < kH; ky++)
                                for (int kx = 0; kx < kW; kx++)
                                {
                                    int y = oy * dH - pH + ky;
                                    int x = ox * dW - pW + kx;
                                    if ((uint)y >= (uint)ih || (uint)x >= (uint)iw) continue;
                                    float xv = input[((bi * inCh + ic) * ih + y) * iw + x];
                                    float wv = weight[((oc * inCh + ic) * kH + ky) * kW + kx];
                                    acc += xv * wv;
                                }
                        result[((bi * outCh + oc) * oh + oy) * ow + ox] = (float)acc;
                    }

        return result;
    }

    private static float[] RefInterpolateNearest(float[] input, int n, int c, int ih, int iw, int scaleH, int scaleW)
    {
        int oh = ih * scaleH;
        int ow = iw * scaleW;
        float[] result = new float[n * c * oh * ow];
        for (int bi = 0; bi < n; bi++)
            for (int ci = 0; ci < c; ci++)
                for (int oy = 0; oy < oh; oy++)
                    for (int ox = 0; ox < ow; ox++)
                        result[((bi * c + ci) * oh + oy) * ow + ox] = input[((bi * c + ci) * ih + oy / scaleH) * iw + ox / scaleW];
        return result;
    }

    private static float[] RefGroupNorm(float[] input, float[] gamma, float[] beta, int n, int c, int h, int w, int groups, float eps)
    {
        float[] result = new float[input.Length];
        int groupCh = c / groups;
        int spatial = h * w;
        for (int bi = 0; bi < n; bi++)
            for (int gi = 0; gi < groups; gi++)
            {
                int baseOff = (bi * c + gi * groupCh) * spatial;
                int groupElems = groupCh * spatial;
                double mean = 0;
                for (int i = 0; i < groupElems; i++) mean += input[baseOff + i];
                mean /= groupElems;
                double var = 0;
                for (int i = 0; i < groupElems; i++)
                {
                    double d = input[baseOff + i] - mean;
                    var += d * d;
                }
                double inv = 1.0 / Math.Sqrt(var / groupElems + eps);
                for (int ch = 0; ch < groupCh; ch++)
                {
                    int ci = gi * groupCh + ch;
                    int off = baseOff + ch * spatial;
                    for (int s = 0; s < spatial; s++)
                        result[off + s] = (float)((input[off + s] - mean) * inv * gamma[ci] + beta[ci]);
                }
            }
        return result;
    }

    private static float[] RefQkNormRope3Axis(
        float[] qkv, float[] weight,
        float[] cos0, float[] sin0, int len0,
        float[] cos1, float[] sin1, int len1,
        float[] cos2, float[] sin2, int len2,
        int[] pos, int n, int heads, int headDim, float eps)
    {
        float[] result = (float[])qkv.Clone();
        for (int t = 0; t < n; t++)
            for (int h = 0; h < heads; h++)
            {
                int off = (t * heads + h) * headDim;
                double sq = 0;
                for (int d = 0; d < headDim; d++) sq += result[off + d] * result[off + d];
                float inv = 1f / MathF.Sqrt((float)(sq / headDim) + eps);
                for (int d = 0; d < headDim; d++) result[off + d] *= inv * weight[d];

                int p0 = Math.Clamp(pos[t * 3], 0, len0 - 1);
                int p1 = Math.Clamp(pos[t * 3 + 1], 0, len1 - 1);
                int p2 = Math.Clamp(pos[t * 3 + 2], 0, len2 - 1);
                for (int j = 0; j < headDim / 2; j++)
                {
                    float c, s;
                    if (j < 16)
                    {
                        c = cos0[p0 * 16 + j];
                        s = sin0[p0 * 16 + j];
                    }
                    else if (j < 40)
                    {
                        int k = j - 16;
                        c = cos1[p1 * 24 + k];
                        s = sin1[p1 * 24 + k];
                    }
                    else
                    {
                        int k = j - 40;
                        c = cos2[p2 * 24 + k];
                        s = sin2[p2 * 24 + k];
                    }
                    float re = result[off + 2 * j];
                    float im = result[off + 2 * j + 1];
                    result[off + 2 * j] = re * c - im * s;
                    result[off + 2 * j + 1] = re * s + im * c;
                }
            }
        return result;
    }

    private static float[] RefAttentionBsd(float[] q, float[] k, float[] v, int batch, int seq, int dim, float scale)
    {
        float[] result = new float[q.Length];
        for (int bi = 0; bi < batch; bi++)
            for (int qi = 0; qi < seq; qi++)
            {
                float[] scores = new float[seq];
                float max = float.NegativeInfinity;
                for (int kj = 0; kj < seq; kj++)
                {
                    double dot = 0;
                    for (int d = 0; d < dim; d++)
                        dot += q[(bi * seq + qi) * dim + d] * k[(bi * seq + kj) * dim + d];
                    float score = (float)dot * scale;
                    scores[kj] = score;
                    if (score > max) max = score;
                }
                double sum = 0;
                for (int kj = 0; kj < seq; kj++) sum += Math.Exp(scores[kj] - max);
                for (int d = 0; d < dim; d++)
                {
                    double acc = 0;
                    for (int kj = 0; kj < seq; kj++)
                        acc += Math.Exp(scores[kj] - max) / sum * v[(bi * seq + kj) * dim + d];
                    result[(bi * seq + qi) * dim + d] = (float)acc;
                }
            }
        return result;
    }

    private static float[] RefAttentionNchw(float[] q, float[] k, float[] v, int batch, int channels, int h, int w, float scale)
    {
        int seq = h * w;
        float[] qb = new float[batch * seq * channels];
        float[] kb = new float[qb.Length];
        float[] vb = new float[qb.Length];
        for (int bi = 0; bi < batch; bi++)
            for (int c = 0; c < channels; c++)
                for (int s = 0; s < seq; s++)
                {
                    int src = ((bi * channels + c) * h + s / w) * w + s % w;
                    int dst = (bi * seq + s) * channels + c;
                    qb[dst] = q[src];
                    kb[dst] = k[src];
                    vb[dst] = v[src];
                }

        float[] bsd = RefAttentionBsd(qb, kb, vb, batch, seq, channels, scale);
        float[] result = new float[q.Length];
        for (int bi = 0; bi < batch; bi++)
            for (int c = 0; c < channels; c++)
                for (int s = 0; s < seq; s++)
                    result[((bi * channels + c) * h + s / w) * w + s % w] = bsd[(bi * seq + s) * channels + c];
        return result;
    }

    private static float[] MakeSequence(int length, float scale, float bias)
    {
        float[] data = new float[length];
        for (int i = 0; i < data.Length; i++)
            data[i] = bias + scale * ((i % 23) - 11);
        return data;
    }

    private static float[] MakeTrigTable(int len, int half, bool cosine)
    {
        float[] table = new float[len * half];
        for (int p = 0; p < len; p++)
            for (int i = 0; i < half; i++)
            {
                float angle = (p + 1) * (i + 1) * 0.013f;
                table[p * half + i] = cosine ? MathF.Cos(angle) : MathF.Sin(angle);
            }
        return table;
    }

    private static float[] ToArray(Tensor tensor)
    {
        float[] result = new float[tensor.ElementCount()];
        tensor.CopyToArray(result);
        return result;
    }

    private static void CheckClose(string name, float[] actual, float[] expected, float tolerance)
    {
        if (actual.Length != expected.Length)
            throw new InvalidOperationException($"{name}: length mismatch actual={actual.Length} expected={expected.Length}");

        float maxAbs = 0;
        int maxIndex = -1;
        for (int i = 0; i < actual.Length; i++)
        {
            float diff = MathF.Abs(actual[i] - expected[i]);
            if (diff > maxAbs)
            {
                maxAbs = diff;
                maxIndex = i;
            }
        }

        Console.WriteLine($"{name}: max_abs={maxAbs:G6} at {maxIndex}");
        if (maxAbs > tolerance || float.IsNaN(maxAbs))
            throw new InvalidOperationException($"{name}: max_abs {maxAbs:G8} exceeds tolerance {tolerance:G8} at {maxIndex}; actual={actual[maxIndex]:G8} expected={expected[maxIndex]:G8}");
    }

    private static unsafe Tensor ToTensor(IAllocator allocator, float[] data, params long[] shape)
    {
        var t = new Tensor(allocator, DType.Float32, shape);
        float* p = TensorComputePrimitives.GetFloatPointer(t);
        fixed (float* s = data) Buffer.MemoryCopy(s, p, t.ElementCount() * 4, data.Length * 4);
        return t;
    }

    private static Tensor ToTensor(IAllocator allocator, int[] data, params long[] shape)
    {
        var t = new Tensor(allocator, DType.Int32, shape);
        t.CopyFrom(data);
        return t;
    }

    // ---------- io helpers ----------
    private static unsafe void WriteFloats(string path, float[] data)
    {
        using var fs = File.Create(path);
        using var bw = new BinaryWriter(fs);
        fixed (float* p = data)
        {
            var span = new ReadOnlySpan<byte>(p, data.Length * 4);
            bw.Write(span);
        }
    }

    private static unsafe float[] ReadFloats(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        if (bytes.Length % 4 != 0) throw new ArgumentException($"{path}: byte length {bytes.Length} not divisible by 4");
        float[] data = new float[bytes.Length / 4];
        fixed (float* p = data)
        {
            var span = new Span<byte>(p, data.Length * 4);
            new ReadOnlySpan<byte>(bytes).CopyTo(span);
        }
        return data;
    }
}
