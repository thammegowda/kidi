# Coding Guidelines

Kidi uses C++23 and a compact, standard-library-like style. These rules apply
to kidi-owned C++ code. Code under `third_party/` follows its upstream project.

## Language and APIs

- Require C++23.
- Use trailing return types for explicit function returns: `auto function(...) -> Type`.
  Put qualifiers before the arrow, e.g. `auto size() const noexcept -> std::size_t`.
  Constructors, destructors, conversion operators, and deduced-return functions
  keep their natural syntax. Preserve C and embedded shader signatures.
- Prefer standard-library types and vocabulary: RAII, value semantics,
  `std::span`, ranges, smart pointers, and algorithms.
- In nested `kidi` namespaces, use the root error vocabulary unqualified:
  `Result<T>`, `Error`, and `ErrorCode`. External code uses `kidi::Result<T>`.
- Do not spell the underlying `std::expected<T, core::Error>` directly.
- Keep ownership explicit. Prefer values and references; use pointers only when
  nullability or indirection is part of the contract.
- Keep public APIs small and typed. Do not expose dependency-specific types
  unless the dependency is itself the API boundary.
- Keep hot-path arguments borrowed; do not copy shared owners just to dispatch
  an operation. Reuse scratch buffers and metadata capacity; allocate before
  token loops or during shape preparation/warmup. Arena reuse must respect live
  tensor aliases and unfinished device work. Do not remove lifetime ownership
  merely to avoid reference counting.
- Omit `[[nodiscard]]` in Kidi-owned code. Callers are responsible for checking
  return values and handling errors.
- Use `func(...)` for nonmutating tensor operations and `func_(Tensor&, ...)`
  for explicit in-place updates returning the same `Tensor&`. Preserve destination
  shape, dtype, and storage; aliases observe mutations. Dispatch scopes the
  thread-local `ops::is_inplace` flag with RAII and restores it on exceptions.
  Ordinary operations always select immutable execution, regardless of an outer
  flag value. Do not toggle the flag manually in model code.
- Neural layers and models derive from `Module`, implement typed `forward(...)`,
  and use `<Name>Impl` for the implementation with `KIDI_MODULE(Name)` declaring
  the `ModuleHolder<NameImpl>` alias. Construct via `Name(args...)`, not
  `std::make_shared<NameImpl>(args...)`; use `Name{nullptr}` for an empty holder.
  Prefer shared ownership at composition
  boundaries; borrow `Impl&`/`const Impl&` or use `->forward` without copying the
  holder inside hot paths. Use `ptr()` when an explicit shared pointer is needed.
- Register parameter members and child modules during construction. Use typed
  `ModuleList<Impl>` / `ModuleMap<Impl>` for registered containers. Module objects
  are nonmovable so registered tensor-member addresses remain valid. Use
  `set_state(..., /*copy=*/true)`, not in-place weight mutation, to replace prepared parameters.
- Constructors take dimensions/structure, not checkpoint objects or name prefixes.
  Registered module paths define state keys. Use scoped `ModuleScope` for thread-local
  dtype, allocation and device defaults; do not thread those arguments through every
  layer or read them during forward execution. `set_state` binds validated checkpoint
  state after construction; same-device buffers are shared, cross-device buffers are
  transferred. Respect parameter ties and atomic loading on failure.
- Infer execution placement from the captured model, input tensor, or context.
  Query `device.profile()` for runtime-adapted device capabilities and execution
  policy (compute, sampling, attention, memory, placement, fusion, prefill,
  replay, and dispatch). Derive composite requirements rather than adding a flag
  for each branch or model, and prefer typed strategies for multi-state choices.
  Defaults live in `tensor::DEFAULT_DEVICE_PROFILES` and backends adapt them at
  runtime via `Backend::configure_profile(DeviceProfile&)`; parameter placement
  is resolved by `device.parameter_device(role, kind)`.
  Do not enumerate backend identities in model/layer equations. Backend selection,
  registration, and backend implementations may identify devices explicitly.
  Use tensor transfer APIs for device initialization and host readback; preserve
  deferred-read lifetimes and reject mismatched activation devices.

## Naming

- Classes, structs, enums, and other user-defined types use `TitleCase`.
- Functions and methods, except constructors and destructors, use
  `lowercase_snake_case`.
- Variables, parameters, namespaces, directories, and filenames use
  `lowercase_snake_case`.
- Private data members use `lowercase_snake_case_` with a trailing underscore.
- Enum values and constants use `SCREAMING_UPPER`, including `constexpr` and
  namespace-scope immutable values.
- Third-party API names are used as declared; do not wrap them solely to rename
  symbols.

## Structure

- Co-locate each `.h` and `.cpp` pair at the same directory level.
- Directory structure mirrors namespaces. For example,
  `kidi/runtime/ynn/graph.h` declares names in `kidi::runtime::ynn`.
- Use the module ownership rules in [ARCHITECTURE.md](ARCHITECTURE.md): tensor
  storage, checkpoint I/O, eager ops, shared layers, model topology, inference
  policy, and backend runtime are distinct concerns. Put format readers,
  configuration/package loading, and derived checkpoint caches under
  `kidi::checkpoint`; format-specific implementations use matching subdirectories
  and namespaces there. Model classes own checkpoint schema/compatibility rules,
  conversion/export policy and cache identity through callbacks invoked by the
  framework. Keep file I/O, staging, cache checks and atomic writes generic in
  `kidi::checkpoint`; do not hard-code a model or precision there. Model code also
  owns network definitions, validation and parameter binding. Do not duplicate
  model/layer equations for each backend.
- Model/layer code operates on concrete tensors. Do not reintroduce a symbolic
  model graph, model compiler, lazy fallback, or recorded generation loop.
  Backend-private prepared operators are allowed and must remain invisible to
  model definitions. Capture fixed-shape steps with `Context::replay`: pass
  per-call values such as token IDs and positions as tensors, write remaining
  host values into step inputs, write caches with `scatter_` and index inputs,
  and never read computed tensors on the host inside a step. Use `ops::Failure` within eager computation; translate it
  to `Result<T>` at model/application boundaries. Synchronize before host reads.
- Keep graph recording, validation, session caches, and compiler/executable
  contracts in `kidi::graph`. Backends expose optional graph compilers through
  `OperatorBackend::graph_compiler()`; attached accelerators use the same contract.
  Keep native compilation and command encoding in the backend, and YNNPACK
  operators/packing in YNNPACK. Do not add backend-specific branches to the shared
  capture or replay lifecycle. Preserve output ownership and pending-job lifetimes
  when clearing or evicting sessions.
- Keep implementation details in unnamed namespaces in `.cpp` files.
- Prefer a focused free function over a new class when no state or lifetime is
  being modeled.

## Formatting

- `.clang-format` is authoritative for C++ formatting.
- Use four-space indentation, attached braces, left-aligned pointers and
  references, and a 120-column limit.
- Preserve intentional include groups; do not reformat unrelated code.
- Format changed C++ files before completion.

## Tests

- Test observable contracts, numerical parity, and failure boundaries.
- Avoid timing assertions, cosmetic assertions, and duplicate coverage of
  third-party libraries.
- Test code follows the same naming and formatting rules as production code.
- Native tests use GoogleTest: write `TEST`/`TEST_F` cases, not `main()` harnesses.
  Register them with `kidi_add_test` in `tests/CMakeLists.txt`; each functional binary becomes
  one CTest entry named `Native.<target stem>`. GoogleTest reports individual cases on failure;
  use `--gtest_filter` on the binary for a focused case. Keep suite names unique across binaries
  and case names concise; prefer `Gemma4RefTest.BatchedDecode` over sentence-length names.
  Group closely related variants with scoped traces, but keep distinct contracts and failure
  boundaries separate. Do not register diagnostic dumps as tests.
- Use `GTEST_SKIP()` when hardware or optional fixtures are missing. Optional
  local inputs come from `KIDI_TEST_*` environment variables, not argv.