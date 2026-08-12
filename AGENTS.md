# Instructions for llama.cpp

### Useful Resources

To conserve context space, load these resources as needed:

- [CONTRIBUTING.md](CONTRIBUTING.md)
- [Existing issues](https://github.com/ggml-org/llama.cpp/issues) and [Existing PRs](https://github.com/ggml-org/llama.cpp/pulls) - always search here first
- [Build documentation](docs/build.md)
- [Server development documentation](tools/server/README-dev.md)

## Build/Lint/Test Commands

### Build Commands:
```bash
# Basic build
cmake -B build
cmake --build build --config Release

# Build with specific backend (e.g., CUDA)
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release

# Build with multiple jobs for faster compilation
cmake --build build --config Release -j 8

# Static build
cmake -B build -DBUILD_SHARED_LIBS=OFF
cmake --build build --config Release
```

### Lint Commands:
```bash
# Run clang-format on C/C++ files
find . -name "*.c" -o -name "*.cpp" -o -name "*.h" -o -name "*.hpp" | xargs clang-format -i

# CMake linting
cmake --build build --target clang-tidy 2>/dev/null || echo "clang-tidy not available"
```

### Test Commands:
```bash
# Run all tests with CTest
cd build && ctest -j 8

# Run a specific test (e.g., test-tokenizer-0)
cd build && ctest -R test-tokenizer-0 -V

# Run tests with specific labels
cd build && ctest --label-regex "main" -j 4

# Run tests with specific pattern
cd build && ctest -R "test-tokenizer" -V

# Build and run a single test file manually
cd build && cmake --build . --target test-tokenizer-0
./bin/test-tokenizer-0 --help
```

## Code Style Guidelines

### General Coding Style:
- Use 4 spaces for indentation (no tabs)
- Brackets on the same line as the control statement
- Vertical alignment for readability
- Avoid fancy modern STL constructs - prefer basic `for` loops
- Use sized integer types such as `int32_t` in the public API
- Clean up trailing whitespaces

### Naming Conventions:
- Use `snake_case` for function, variable and type names
- Naming optimizes for longest common prefix
- Enum values are in upper case and prefixed with the enum name
- General pattern: `<class>_<method>` where `<method>` is `<action>_<noun>`
- Use `_t` suffix for opaque types

### C/C++ Specific Guidelines:
- Declare structs with `struct foo {}` instead of `typedef struct foo {} foo`
- C++ code should omit optional `struct` and `enum` keywords when not necessary
- C/C++ filenames are all lowercase with dashes
- Headers use `.h` extension, source files use `.c` or `.cpp` extension

### Error Handling:
- Prefer explicit error checking over exceptions
- Use return codes for error propagation
- Log errors appropriately using the existing logging infrastructure

### Code Organization:
- Follow existing patterns in the codebase
- Keep it simple - avoid templates, complex STL constructs
- When in doubt, use `clang-format` (from clang-tools v15+) to format added code
- For anything not covered, refer to the [C++ Core Guidelines](https://isocpp.github.io/CppCoreGuidelines/CppCoreGuidelines)
