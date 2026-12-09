# numkit/hdf5

[![License: 0BSD](https://img.shields.io/badge/License-0BSD-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://en.wikipedia.org/wiki/C%2B%2B20)

High-level and low-level HDF5 I/O module for **[NumKit](https://github.com/numkit/numkit)**, built on `numkit_value`, `numkit_sys` (`FsContext`), and [`keel::hdf5`](https://github.com/keelcpp/hdf5).

---

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

---

## Features

- **High-Level `h5*` API (`include/numkit/hdf5.hpp`)**: `h5info`, `h5disp`, `h5create` (supporting `Datatype`, `ChunkSize`, `Deflate`, `Shuffle`, `Fletcher32`, `FillValue`, `TextEncoding`), `h5read`, `h5write` (1-based `start`/`count`/`stride` hyperslab selections), `h5readatt`, and `h5writeatt`.
- **Low-Level `H5*` / `H5ML` Bindings**: Wrappers for files (`H5F`), groups (`H5G`), datasets (`H5D`), attributes (`H5A`), dataspaces (`H5S`), datatypes (`H5T`, including compound types), links (`H5L`), objects (`H5O`), property lists (`H5P`, DCPL, external storage), and references (`H5R`).
- **VFS Integration**: Resolves paths through `numkit::FsContext` for both native and virtual filesystems.

---

## Building & Testing

CMake target: `numkit_hdf5` (alias `numkit::hdf5`), test binary: `numkit_hdf5_test` (`tests/cpp_api_test.cpp`).

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

---

## License

This software is released under the **[BSD Zero Clause License (0BSD)](LICENSE)**.
