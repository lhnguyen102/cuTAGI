# Plan changes

Read this before starting any PR. One entry per change found while implementing a PR that
alters the design, an interface, or a later PR's plan. Newest first.

## Rules

- the PR that finds the change, in the same pull request:
  1. adds an entry here
  2. edits the affected later `prNN/plan-phase-N.md` files (scope, files, expected results)
     and adds the entry id under their "Changes from earlier PRs"
  3. updates `2026-12-13_design.md` if a decision or an interface changed (new D-number)
- measured numbers (benchmarks, accuracy, CE) go to `prNN/results.md`, not here
- no entry for changes that stay inside one phase

## Entry format

```
### C<n>  <date>  found in prNN.phase  ->  affects prAA, prBB
what:   the change, one or two lines
why:    the fact that forced it (test, measurement, legacy behaviour)
edited: files changed (design sections, phase files)
```

## Entries

### C27  2026-12-20  found in pr06.3  ->  affects pr07-pr11 (every new layer), pr08 (phase 3), pr12 (phase 1)
what:   Layer gets two pure virtuals for net.graph(): repr() ("Linear(784, 100)") and
        kernel(saved), the kern:: function that forward ran ("moment_gemm_fwd 128x64x8", "add").
        Saved.fwd_cfg keeps the Cfg of a MomentGemm forward on cuda. Plan::kernel(node) gives
        "view" for a view. Net::graph() returns the nodes of the last forward's plan and Python
        renders them (Module.graph("text" | "json"), pytagi/stealth/graph.py), not
        Plan::graph(Format) in C++. net inputs are nodes too, layer "Input". names: layer path;
        "<path>#<id>" for a layer that runs at several nodes; "<kind>#<id>" for a primitive or
        an input ("Add#4", not "b1.add"). inspect needs net.keep_edges = True before the forward
        pass: PlanKey.keep_edges keeps every edge to the end of the plan; off (default) it
        raises. graph / inspect sit on Module, not Sequential. the ResNetBlock and LayerBlock
        shims take the legacy constructor arguments only, not legacy's buffer properties.
        test legacy_map.state_dict_from_legacy reads the keys of legacy blocks
why:    the plan reuses the slot of an edge that no backward reads (C25), so inspect cannot read
        every node of a normal pass, and keeping them always would give up the memory that
        liveness saves. json in C++ would need its own string escaping; json.dumps has it.
        primitives have no path (C26)
edited: 2026-12-13_design.md sec 3, 5.5, 5.6, 5.8, 9; pr07/plan-phase-{1,2}.md,
        pr08/plan-phase-{1,2,3}.md, pr09/plan-phase-1.md, pr10/plan-phase-{1,2}.md,
        pr11/plan-phase-1.md, pr12/plan-phase-1.md

### C26  2026-12-20  found in pr06.2  ->  affects pr06 (phase 3), pr08 (phase 3), pr12 (phase 1)
what:   views alias the slot of their input only where the output is contiguous in it: reshape,
        flatten, split along a dimension whose leading dimensions are all 1
        (Layer::view_offset). permute, other splits and cat copy with kern::copy (CopyLayout,
        rank <= 4); the backward of every view and of cat copies the delta. cat in place and
        delta aliasing of views are left to pr12.1 (D26). kern:: gains add, mul_const, zero,
        copy (kern/elementwise.h). Plan::delta(NodeId) -> output_delta(output index); a net
        input that no output depends on gets input delta 0. Net(NamedLayers, TraceFn): layers
        by path, state_dict keys =
        layer path ("block.linear.weight.mu"; Sequential keeps "0.weight.mu").
        Net::forward(vector<HostMoments>) -> vector<Moments>, input_delta() -> one per input;
        Python net(mu, var) for one input, net(Moments, ...) for several; several outputs come
        back as a tuple. observe(vector<Observation{output index, model}>); Python
        net.observe({out: (y, model)}) keys by the returned Moments objects (Moments compares
        by identity now). Plan::backward runs a node only if one of its inputs' delta is
        needed (generalizes pr06.1's skip of nodes that read only net inputs). a node whose
        output nothing reads runs forward, skips backward and zeroes its param deltas (closes
        C25's open point). a layer with params at two nodes raises (tied weights: sec 11).
        var decay skips every readout: a node with params whose output reaches no other node
        with params (was: the last node with params). Python: TracedMoments (subclass of
        Moments) is the trace placeholder; Layer base class; split / reshape / flatten /
        permute / cat follow torch. "views copy no data" is tested through the eval pool
        bytes, not a pointer accessor
why:    Moments edges have no strides (C5), so a permute or a split of an inner dimension
        cannot be a view; strides on edges would touch every layer (owner decision: alias +
        copy). backward overwrites din (Layer contract), so a view that aliased its delta
        would need region bookkeeping in the plan. Sequential's chain trace had no names to
        give a Module's layers. several heads each are a readout; the last one alone would
        decay the others. MNIST MLP pool bytes unchanged from pr06.1 (pr06/results.md)
edited: 2026-12-13_design.md D21, D26, sec 5.2, 5.4, 5.5, 5.6, 5.8, 5.9; pr06/plan-phase-3.md,
        pr08/plan-phase-3.md, pr12/plan-phase-1.md

### C25  2026-12-20  found in pr06.1  ->  affects pr06 (phases 2, 3), pr07 (phase 2), pr08 (phase 3), pr09 (phase 2)
what:   PlanKey = (input shapes, train); pr08.3 adds sparse. net.train() / net.eval() exist
        from pr06.1 (planned in pr07.2; Ctx.train stays there). an eval plan is forward only:
        no deltas, edges freed after their last reader; observe, set_delta_z, backward after
        an eval forward raise (D25, closes Q2). Layer::saves_input() (default true) /
        saves_output() (default false) tell the plan which edges a Saved points to (C11, C20).
        Net(layers, trace): trace = TraceFn (input shapes -> Tape), from Python; layers own the
        params. Net owns one BufferPool (slots) shared by all its plans; Saved per node lives in
        the Plan. the net-input delta is a Net buffer outside the pool. Saved edges and output
        deltas live to the end of the plan, so backward can run twice. Plan::build(Tape,
        PlanKey) takes no Ctx; it throws on fan-out until pr06.2. Net::to clears the plans.
        Workspace unchanged (one per Net, C11). net.debug_buffer_bytes = pool bytes.
        Net::forward returns a Moments view into the pool, input_delta a MomentsDelta.
        an edge gives up its slot after its last reader, so pr06.3 inspect needs a keep rule
why:    test_sequential sets input_state_update between forward and backward and calls
        backward twice, and pr03-pr05 tests stay unedited; with the input delta in the pool
        the MNIST MLP took more than the chain. legacy allocates no delta buffers in eval.
        one pool per plan would multiply memory by the keys (train, last batch, eval).
        peak bytes: pr06/results.md
edited: 2026-12-13_design.md D25, sec 3, 5.5, 5.6, 5.8, 12; pr06/plan-phase-{2,3}.md,
        pr07/plan-phase-2.md, pr08/plan-phase-3.md, pr09/plan-phase-2.md

### C24  2026-12-20  found in pr05.3  ->  affects pr05 (phase 3), pr06-pr08, pr10 (phases 2, 3), pr11 (phase 2), pr12 (phase 2), pr13 (phase 1)
what:   the V4 / O8 copies of the example loops change the import and the forward pass:
        stealth net(x) takes x shaped (rows, in) and returns Moments, so the copies call
        net(x.reshape(-1, in)) and ravel mu, var; MNIST from the idx files; no net.train/eval.
        Sequential gets device, output_shape and output_z_buffer / input_delta_z_buffer, which
        both return the net (OutputUpdater shim arguments), moved from pr11.2. flat net(x)
        and `mu, var = net(x)` stay in pr13.1. a 5-seed band gate = the stealth mean over the
        seeds inside the legacy min-max band, not each seed. test/stealth/main.py uses fire:
        flags --cpu, --slow (new: runs tests marked slow), -k a,b (was a repeated -k; the
        plans' pytest form -k "a or b" never matched a test)
why:    the copies are adapted, not served by a legacy Sequential surface now (owner decision).
        torchvision is not in pytagi2 (C4). one seed matches legacy to 6e-8 (regression), so the
        seeds at the ends of the band sat 1e-7 outside it; regression_heteros parts from legacy
        after ~20 epochs as legacy CPU and CUDA do (pr05/results.md). fire over argparse: owner
        request
edited: 2026-12-13_design.md sec 5.8, 9; pr05/plan-phase-3.md, pr10/plan-phase-3.md,
        pr11/plan-phase-2.md, pr12/plan-phase-2.md, pr13/plan-phase-1.md; -k a,b in
        pr06/plan-phase-{2,3}, pr07/plan-phase-{2,3}, pr08/plan-phase-2, pr10/plan-phase-2

### C23  2026-12-20  found in pr05.2  ->  affects pr05 (phase 3), pr08 (phase 3)
what:   Python ObservationModel.hrc(num_classes, var), not hrc(tree): the tree is fixed by
        num_classes. y = one class id per token; the output has the shape of y plus num_units
        (legacy HRCSoftmax.len); model.indices(y) -> int32 1-based ids, y.shape + (num_levels,).
        C++ Hrc(num_classes, labels, var_obs) and kern::observe_hrc sit in observation.h and
        kern/observation.h (C22), no observation_hrc.* files. a path unit is computed from the
        label, first_unit[level] + (label >> (num_levels - level)) (kern::HrcTree), no class
        table; labels travel as floats, so num_classes <= 2^24. Hrc takes the dense output
        only: the sparse readout output (tokens, num_levels) is added in pr08.3
why:    legacy Utils.label_to_obs is a cached numpy lookup since #149: 0.045 ms per call at
        B*T = 1024, 50267 classes (70 ms on the first call), not 19 ms. Ha kept the GPU path:
        it copies 1024 labels instead of 16k ids + obs. how Hrc learns that the output is
        sparse depends on pr08.3's Net state. legacy update_using_indices takes ids + obs,
        not labels
edited: 2026-12-13_design.md sec 5.2, 5.7, 9; pr05/plan-phase-{2,3}.md, pr08/plan-phase-3.md

### C22  2026-12-20  found in pr05.1  ->  affects pr05 (phases 2, 3), pr06 (phase 2)
what:   ObservationModel::delta(Ctx, out, dout): an adapter holds its observation as host
        arrays, Gaussian(y, var_obs), Heteroscedastic(y), FromGrad(grad, fisher), and copies
        them to the provider in delta. Net::observe(model). Python ObservationModel.gaussian(var),
        heteroscedastic(), from_grad(grad, fisher) build the adapter from y in
        net.observe(y, model); from_grad takes y = None. y and the arrays have the shape of the
        output (heteroscedastic y: last dimension halved). kernels kern::observe_gaussian,
        observe_heteroscedastic, observe_from_grad (kern/observation.h). HostTensor moved to
        buffer.h. legacy deltas equal stealth's with legacy jcb = 1: the act of the output
        applies its jcb in backward. kern/cuda/observation.cu is compiled with --fmad=false
why:    each model reads other arrays (y and R, y, g and P) and from_grad has no y, so the
        adapter owns them, not the Net. legacy update_heteros forms the noise delta as
        (post - prior) / var in float32, ported unchanged; with FMA contraction cuda was 2.6e-6
        rel off legacy cpu (O2 gate 1e-6). without it stealth cpu and cuda are bit-equal to
        legacy cpu (gaussian, heteroscedastic, 500 seeds). the formula is up to 1.6% off
        float64 (LEGACY_DIFFS.md). each observe allocates and copies its arrays: pr12 work
edited: 2026-12-13_design.md sec 4, 5.2, 5.7, 5.8; pr05/plan-phase-{2,3}.md,
        pr06/plan-phase-2.md

### C21  2026-12-20  found in pr04.3  ->  affects pr04 (phase 3), pr07 (phase 2), pr08 (phase 1)
what:   kern::cpu row sums accumulate in double; kern::cuda sums a row with one block and a
        fixed-order block_reduce (src/kern/cuda/reduce.cu), so both are deterministic.
        row act gate (assert_row_act_close, assert_row_delta_close): rtol 1e-5 + 1e-6 sqrt(cols)
        relative to the output; the delta atol is that rtol of rho_j max|dmu_out| (rho_j^2
        for dvar) + the float32 underflow 1.2e-38. Remax vs ref64 and legacy also allows
        2 x the measured relative error of the MixtureReLU (mu + var) of each library
        (remax_inherited_rtol): it was 1.35 x at most. replaces C19's "vs ref64 keep D2"
why:    a float sum in index order over a 50267-wide row: Remax rows summed to 0.99988, var
        off by 2.8e-4. MixtureReLU var is 2.3e-4 off ref64 in its tail (mu -3.5, var 0.75:
        a^2 cancellation inside C19's atol), and Remax takes log moments of it, so "vs ref64
        keep D2" (C19) did not hold. a C19-atol bound instead would allow 100% at the 1e-6
        floor
edited: 2026-12-13_design.md sec 9; pr04/plan-phase-3.md, pr07/plan-phase-2.md,
        pr08/plan-phase-1.md

### C20  2026-12-20  found in pr04.3  ->  affects pr04 (phase 3), pr06 (phase 1), pr09 (phase 1)
what:   Softmax, Remax, ClosedFormSoftmax backward = expected row Jacobian
        J = (I - mu_out 1^T) diag(rho) (D24), O(cols) per row, not legacy's diagonal jcb.
        rho = mu_out (Softmax, ClosedFormSoftmax: the note's log-normal "MM-Softmax", sec 3),
        P(z > 0) / E[sum M] (Remax). one C++ layer
        RowwiseAct(kern::RowAct), kern::row_act_fwd / row_act_bwd (kern/reduce.h). Saved gets
        `output` (points to the output edge, as input, C11); Saved.jcb holds rho.
        legacy compared on fwd mu, var only; input delta vs ref64 only (+ dense J check, 1^T J
        = 0). forward math as legacy (Ha): Softmax var (p (1 - p))^2 (var + var at the row's
        first max); ClosedFormSoftmax with legacy CUDA's floors, mu in [1e-5, 1], var >= 1e-5
why:    Ha chose the full row Jacobian (Goulet, Nguyen, Florensa-Montilla 2026, "Low-rank Stein
        Jacobians for normalization layers", eq. 4, 5, 7). backward reads mu_out of every
        element of the row, which Saved did not keep. legacy CPU and CUDA ClosedFormSoftmax
        differ (CUDA floors), legacy CUDA Softmax picks the wrong max (LEGACY_DIFFS.md)
edited: 2026-12-13_design.md D24, sec 1, 5.2, 5.5, 9; pr04/plan-phase-3.md,
        pr06/plan-phase-1.md, pr09/plan-phase-1.md

### C19  2026-12-20  found in pr04.2  ->  affects pr04 (phases 2, 3), pr12 (phase 1)
what:   act_at(act, mu, var, index) returns (mu, var, jcb); EvenExp reads the parity of the
        row-major index. the mixture acts are moments of a clamped normal (clamped_normal in
        act_math.h), taken about the clamp point, standardized bounds capped at +-20 so var_in
        0 gives the point-mass limit (legacy: finite too); the 1e-6 floors of legacy CPU kept.
        gate assert_act_close(new, ref, var_atol, mu_atol): vs ref64 mu, jcb rtol 1e-5 + atol
        1e-6, var rtol 1e-5 + atol 1e-6 var_in. vs legacy var atol 1e-6 ((|mu_in| + 1)^2 +
        var_in), 2.9e-5 at mu 4, var 4, so it checks little where the output is floored;
        EvenExp 1e-6 mu_out^2; legacy CUDA MixtureSigmoid, MixtureTanh var not compared.
        monte carlo gate: 3 standard errors + 1e-6 floor + 1e-6 rounding (the standard error
        is 0 where every sample is the same)
why:    legacy var = E[a^2] - E[a]^2 in float32: rel error 1.7e-3 (MixtureReLU, mu 3, var 2.4e-4),
        0.21 (MixtureSigmoid), 0.61 (MixtureTanh near the floor); EvenExp expf(var) - 1: 1.2e-4
        at var 1e-4. legacy CUDA MixtureSigmoid, MixtureTanh var are wrong (LEGACY_DIFFS.md).
        "3-way within D2" holds for mu, jcb and the input delta, not for the legacy var.
        legacy Remax calls mixture_relu_mean_var, so pr04.3 meets the same legacy var precision
edited: 2026-12-13_design.md sec 5.2, 9; pr04/plan-phase-{2,3}.md, pr12/plan-phase-1.md

### C18  2026-12-20  found in pr04.1  ->  affects pr04 (phase 2)
what:   one C++ layer ElementwiseAct(kern::Act) for the 5 acts; Python keeps a class each.
        kern::act_fwd(Act, in, out, jcb) / act_bwd(dout, jcb, din); the formulas sit once in
        src/kern/act_math.h for both adapters. Saved.jcb is a Buffer the layer reserves
        (Buffer::reserve). LeakyReLU slope fixed at 0.1 as legacy. Softplus = log1pf(expf(x))
        (legacy: logf(1 + expf(x)), rel error 0.17 at x = -15; LEGACY_DIFFS.md)
why:    the 5 acts differ by one formula; a class each would repeat forward/backward 5 times
edited: 2026-12-13_design.md sec 5.2, 5.5; pr04/plan-phase-2.md

### C17  2026-12-20  found in pr04.1  ->  affects pr06 (phase 3), pr07 (phase 3), pr11 (phase 2)
what:   V2/V3 "params rtol 1e-4 vs legacy" = assert_v3_param_close: rtol 1e-4 of |before| +
        |delta|, not of the value after the step. test_v3_linear uses it too
why:    MNIST MLP on CUDA: 2 of 78400 first-layer weight means end near 1.3e-6 after the step;
        cuBLAS (legacy) and CuTe add in another order: abs diff 2.3e-10, rel 1.7e-4
edited: 2026-12-13_design.md sec 9; pr06/plan-phase-3.md, pr07/plan-phase-3.md,
        pr11/plan-phase-2.md

### C16  2026-12-20  found in pr04.1  ->  affects pr04 (phase 2)
what:   elementwise act fwd gate (assert_act_close): mu rtol 1e-5; jcb rtol 1e-5 + atol 1e-6;
        var rtol 1e-5 + atol 2 |jcb| 1e-6 var_in
why:    tanh jcb = 1 - t^2 cancels: float32 error is ~1e-7 absolute. pure rtol 1e-5 failed
        4 of 1920 var vs ref64 (rel 1.7e-5 at |x| ~ 3), the same on legacy and stealth
edited: 2026-12-13_design.md sec 9; pr04/plan-phase-2.md

### C15  2026-12-20  found in pr03.2  ->  affects pr03 (phase 3), pr07 (phases 1, 2), pr08 (phase 2), pr10 (phases 1, 2), pr11 (phase 1)
what:   with no set_cap_factor, step clips with legacy's batch rule: 0.1 for 1 sample, 2 below
        256, 3 from 256 (update::default_cap_factor). Net counts the rows of each layer's
        input (all dimensions but the last). legacy counts the same for Linear, LayerNorm,
        RMSNorm and attention, but N of (N, C, H, W) for Conv2d, BatchNorm2d, ConvTranspose2d,
        and the batch B for Embedding, LSTM, SLSTM, SLinear. pr07.1 adds the hook that lets a
        layer give its own count (default: rows)
why:    V3 and V4 compare against legacy runs that never call set_cap_factor (Ha: legacy rule)
edited: 2026-12-13_design.md sec 5.9; pr03/plan-phase-3.md, pr07/plan-phase-{1,2}.md,
        pr08/plan-phase-2.md, pr10/plan-phase-{1,2}.md, pr11/plan-phase-1.md

### C14  2026-12-20  found in pr03.2  ->  affects pr06 (phase 1), pr13 (phase 1)
what:   update:: has no Cfg. step(Ctx, Param, cap_factor, var_factor) runs kern::update_param
        (kern/update.h); Net holds one VarDecay {tau, min_gain, num_steps} that gives the
        factor of each step. the decay skips the readout (last layer with params) and every
        param whose name ends in "bias". Net::step needs a backward since the last step.
        state_dict = layer-ordered (key, host tensor) list; load_state_dict is strict and
        changes nothing on a missing or unexpected key or a shape mismatch. num_steps is not
        in the state_dict
why:    the decay factor depends on the step count, which a Cfg does not carry; legacy keeps
        one count per layer, but all of them advance together. legacy decays var_w only.
        legacy state_dict has no step count either; legacy save() keeps it
edited: 2026-12-13_design.md sec 5.2, 5.8, 5.9; pr06/plan-phase-1.md, pr13/plan-phase-1.md

### C13  2026-12-20  found in pr03.1  ->  affects pr11 (phase 2), pr13 (phase 1)
what:   net.input_delta() and net.input_state_update exist since pr03.1 (planned in pr11.2).
        Python names follow stealth, not legacy: Moments(mu, var) and MomentsDelta(dmu, dvar)
        come back in the shape of the tensor, layer.bias is Moments | None (legacy: bool)
why:    V1 compares the input delta of a single layer; without the flag, backward skips the
        input delta of the first layer, as legacy
edited: 2026-12-13_design.md sec 5.8; pr11/plan-phase-2.md, pr13/plan-phase-1.md

### C12  2026-12-20  found in pr03.1  ->  affects pr07 (phase 1), pr10 (phase 1), pr11 (phase 1), pr13 (phase 1)
what:   two pieces no phase file listed.
        param_init.h: manual_seed, init_scale (He, Xavier), gaussian_init; constructor args
        gain_weight, gain_bias, init_method as legacy. same seed -> Linear bit-equal to legacy
        kern::moment_gemm_bwd_bias: bias delta = var_b * sum over rows of dz
why:    a net must be usable without loading parameters, and V4 compares runs of the same seed.
        bwd_par covers the bias only with a (M, 1) matrix of ones as A
edited: 2026-12-13_design.md sec 5.2, 5.5; pr07/plan-phase-1.md, pr10/plan-phase-1.md,
        pr11/plan-phase-1.md, pr13/plan-phase-1.md

### C11  2026-12-20  found in pr03.1  ->  affects pr04 (phase 1), pr06 (phase 1)
what:   Saved points to the layer input, it does not copy it: whoever owns the edge keeps it
        unchanged until backward. memory is owned by Buffer / MomentsBuffer (buffer.h). a Net
        owns one CUDA stream and one Workspace; all nets share tune::process_tuner()
why:    a copy of mu_a per Linear costs memory and a pass over it. two Tuners would each write
        the cache file from their own picks and drop the picks of the other
edited: 2026-12-13_design.md sec 5.3, 5.5; pr04/plan-phase-1.md, pr06/plan-phase-1.md

### C10  2026-12-20  found in pr03.1  ->  affects pr03 (phase 2), pr07 (phase 2), pr09 (phase 1)
what:   Layer starts without set_option, diagnostics and Ctx.train; each is added by the first
        phase that calls it: train pr07.2, diagnostics pr09.1, set_option when a net setter has to
        reach a layer. Param = {name, value, delta}, so no separate ParamDeltas.
        C++17 has no std::span: the interface takes const std::vector<T>&
why:    no layer before those phases has an option, a diagnostic or a train/eval difference, so
        the types Value and Diag would be guesses. every reader of a delta also needs its value
edited: 2026-12-13_design.md sec 4, 5.5, 5.9; pr03/plan-phase-{1,2}.md, pr07/plan-phase-2.md,
        pr09/plan-phase-1.md

### C9  2026-12-19  found in pr02.3  ->  affects design only
what:   the tuner times each candidate 10 times, not 3 (1 warmup kept)
why:    the desktop shares the GPU. with 3 runs a B2 run picked and cached a Cfg 1.6x slower than
        cuBLAS; under a synthetic load 3 runs gave wrong picks, 10 gave none (pr02/results.md)
edited: 2026-12-13_design.md sec 5.3

### C8  2026-12-19  found in pr02.3  ->  affects pr08 (phase 3), pr12 (phases 1, 2, 3)
what:   on large shapes cuBLAS is faster than every fused CuTe Cfg, so the tuner picks it: large
        GEMMs run at legacy speed, not 1.1-1.3x faster. registry = 10 CuTe Cfg + cuBLAS, all with
        2 stages and <= 48 KB shared memory, no smem filter. no_split_k excludes cuBLAS, so the
        dense readout is slower than legacy
why:    measured, pr02/results.md phase 3: cuBLAS vs best CuTe, 3 stages vs 2, tile depth 16 vs 8,
        readout
edited: 2026-12-13_design.md sec 5.2, 5.3, 6; pr08/plan-phase-3.md, pr12/plan-phase-{1,2,3}.md

### C7  2026-12-19  found in pr02.3  ->  affects pr03 (phase 1), pr08 (phase 3)
what:   kern::cuda::moment_gemm_* take (Cfg, Workspace&); Workspace (stealth/workspace.h) holds the
        split-K and cuBLAS temporaries and is owned by the caller. Tuner::pick passes
        run_candidate only the Cfg; tune::pick_moment_gemm_* own the scratch outputs. no kernel
        has beta=1, so the "beta=1 after tuning" check of pr02.3 has no subject and is not written
why:    one shared buffer inside kern:: would race once there are several streams. a Tuner without
        CUDA is testable with a fake kernel. pick_* receive only the layout of the real output,
        so a timed run cannot write it (D16). nothing in pr03-pr13 asks for an accumulating GEMM
edited: 2026-12-13_design.md sec 5.2, 5.3; pr03/plan-phase-1.md, pr08/plan-phase-3.md

### C6  2026-12-19  found in pr02.2  ->  affects pr03 (phase 1)
what:   kern:: functions take Provider (kern/provider.h) but no Stream: kern::cuda runs on the
        default stream. pr03.1 adds the Stream argument together with Ctx
why:    nothing before Ctx (pr03.1) owns a stream, so the argument would have no caller
edited: 2026-12-13_design.md sec 5.2; pr03/plan-phase-1.md

### C5  2026-12-19  found in pr02.1  ->  affects pr02 (phase 2), pr12 (phase 2)
what:   MomentsView / MomentsDeltaView = plain struct: two pointers + MatrixLayout {rows, cols,
        row_stride, col_stride}. not a CuTe tensor pair. the CUDA kernels build cute::Tensor
        from it inside the .cu files. two strides cannot express im2col, so the implicit
        im2col layout (pr12.2) is a cute::Layout on the CUDA side, not in moments_view.h
why:    CuTe headers do not compile without the CUDA toolkit, and the CPU adapter takes the same
        views. CI builds CPU-only wheels (macOS, Windows); cutagi_stealth is not in them yet
edited: 2026-12-13_design.md sec 5.1, 5.2; pr02/plan-phase-2.md, pr12/plan-phase-2.md

### C4  2026-12-13  found in pr01.3  ->  affects pr12 (V5 baselines)
what:   B1 runs benchmarks/stealth/b1_legacy_step.py (10 warmup + 50 timed train steps, random
        batches, B=128), not the example scripts: ResNet-18 as in cifar_resnet_bench.py, the
        mnist_bench.py MLP re-declared. ms/iter from a plain run, kernel groups from an nsys
        run, 30 s idle before each
why:    resnet18_cifar10.py trains CNN_NET (ResNet-18 commented out); cifar_resnet_bench.py
        (B=256) and mnist_bench.py run full epochs with no step limit or timing and import
        torchvision, which the conda env pytagi2 lacks; hot back-to-back runs differed by 4%
edited: pr01/plan-phase-3 files list (driver + package __init__); design sec 6 (B1 numbers);
        pr12/plan-phase-1.md, pr12/plan-phase-3.md

### C3  2026-12-13  found in pr01.2  ->  affects pr02 (first D2 callers)
what:   D2 (|mu_a||mu_b|)_row = max over k, n of |mu_a[m,k] mu_b[k,n]| per output row m
why:    D2 did not say max, mean or sum; the sum over K gives a gate ~K^1.5 looser (Ha: max)
edited: 2026-12-13_design.md D2; test/stealth/tolerance.py docstring

### C2  2026-12-13  found in pr01.2  ->  affects every later phase's legacy test count
what:   test/py_unit/main.py discovers only test/py_unit (was: the current directory). exception
        to D9 "legacy untouched"
why:    run from the repo root it also ran test/stealth: 74 tests instead of base 68, so "same
        pass count as base" would drift as stealth tests are added
edited: test/py_unit/main.py; no phase file (the legacy count stays 68); D9 text kept: only
        the test runner changed, no legacy layer, kernel or binding

### C1  2026-12-13  found in pr01.1  ->  affects design only
what:   the pybind module is the top-level `cutagi_stealth`, not the submodule `cutagi.stealth`
why:    separate CMake target (sm 80;86) next to legacy `cutagi` (75;80;86); pr01.1 and pr02.1
        already name it `cutagi_stealth`. no D-number: naming fix, no decision changed
edited: 2026-12-13_design.md sec 3, 4, 10
