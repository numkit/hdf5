/// @file hdf5.hpp
/// @defgroup group_hdf5 Hierarchical Data Format (HDF5) High-Level and Low-Level APIs
/// @brief Pure L1 HDF5 inspection, dataset creation, hyperslab I/O, attributes, and `H5*` handle bindings over `keel::hdf5`.
#pragma once

#include <keel/core.h>
#include <keel/function_ref.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>

#include <numkit/sys/fs_context.hpp>
#include <numkit/value/value.hpp>

#ifndef NUMKIT_HDF5_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_HDF5_EXPORTS)
#      define NUMKIT_HDF5_API __declspec(dllexport)
#    elif defined(NUMKIT_HDF5_STATIC)
#      define NUMKIT_HDF5_API
#    else
#      define NUMKIT_HDF5_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_HDF5_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_HDF5_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
} // namespace numkit

namespace numkit::hdf5 {

/// @addtogroup group_hdf5
/// @{

/// @brief Register high-level `h5*` and low-level `H5*` / `H5ML` builtins into \p ctx.
/// @param ctx  Target plugin context receiving the HDF5 entries and classes.
NUMKIT_HDF5_API void install(PluginContext &ctx);

/// @brief Inspect metadata of an HDF5 file, group, dataset, or committed datatype (`info = h5info(filename[, location])`).
/// @param filename  HDF5 file path.
/// @param location  Optional object path starting with `'/'`.
/// @param opts      Optional Name-Value parameters (`'TextEncoding'`).
/// @param fs        Filesystem session (`nullptr` uses native default).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Structured metadata Value.
[[nodiscard]] NUMKIT_HDF5_API Value h5info(
    const Value &filename,
    const Value &location = Value(),
    keel::ArrayRef<Value> opts = {},
    FsContext *fs = nullptr,
    keel::Allocator *mr = nullptr);

/// @brief Render a human-readable summary of an HDF5 file or object to \p out (`h5disp(filename[, location][, mode])`).
/// @param filename  HDF5 file path.
/// @param out       Text sink callback receiving formatted lines.
/// @param opts      Optional location, mode (`'simple'`/`'min'`), and Name-Value options.
/// @param fs        Filesystem session (`nullptr` uses native default).
/// @param mr        Memory resource for scratch/output allocation (`nullptr` for process default).
NUMKIT_HDF5_API void h5disp(
    const Value &filename,
    keel::FunctionRef<void(keel::StringRef)> out,
    keel::ArrayRef<Value> opts = {},
    FsContext *fs = nullptr,
    keel::Allocator *mr = nullptr);

/// @brief Create a new dataset in an HDF5 file (`h5create(filename, datasetname, size, ...)`).
/// @param filename     HDF5 file path (created if absent).
/// @param datasetname  Dataset path starting with `'/'`.
/// @param sz           Dataset extents vector (or `Inf` for unlimited dimensions).
/// @param opts         Optional Name-Value pairs (`'Datatype'`, `'ChunkSize'`, `'Deflate'`, `'Shuffle'`, `'Fletcher32'`, `'FillValue'`, `'TextEncoding'`).
/// @param fs           Filesystem session (`nullptr` uses native default).
/// @param mr           Memory resource (`nullptr` for process default).
NUMKIT_HDF5_API void h5create(
    const Value &filename,
    const Value &datasetname,
    const Value &sz,
    keel::ArrayRef<Value> opts = {},
    FsContext *fs = nullptr,
    keel::Allocator *mr = nullptr);

/// @brief Read data from an HDF5 dataset (`data = h5read(filename, datasetname[, start, count[, stride]])`).
/// @param filename     HDF5 file path.
/// @param datasetname  Dataset path starting with `'/'`.
/// @param opts         Optional `[start, count[, stride]]` 1-based hyperslab bounds.
/// @param fs           Filesystem session (`nullptr` uses native default).
/// @param mr           Memory resource for output allocation (`nullptr` for process default).
/// @return             Decoded dataset array Value.
[[nodiscard]] NUMKIT_HDF5_API Value h5read(
    const Value &filename,
    const Value &datasetname,
    keel::ArrayRef<Value> opts = {},
    FsContext *fs = nullptr,
    keel::Allocator *mr = nullptr);

/// @brief Write data to an existing HDF5 dataset (`h5write(filename, datasetname, data[, start, count[, stride]])`).
/// @param filename     HDF5 file path.
/// @param datasetname  Dataset path starting with `'/'`.
/// @param data         Numeric, logical, char, or string data array matching selection size.
/// @param opts         Optional `[start, count[, stride]]` 1-based hyperslab bounds.
/// @param fs           Filesystem session (`nullptr` uses native default).
/// @param mr           Memory resource (`nullptr` for process default).
NUMKIT_HDF5_API void h5write(
    const Value &filename,
    const Value &datasetname,
    const Value &data,
    keel::ArrayRef<Value> opts = {},
    FsContext *fs = nullptr,
    keel::Allocator *mr = nullptr);

/// @brief Read an attribute attached to an HDF5 group, dataset, or datatype (`val = h5readatt(filename, location, attname)`).
/// @param filename  HDF5 file path.
/// @param location  Object path starting with `'/'`.
/// @param attname   Attribute name.
/// @param opts      Optional Name-Value parameters (`'TextEncoding'`).
/// @param fs        Filesystem session (`nullptr` uses native default).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Decoded attribute Value.
[[nodiscard]] NUMKIT_HDF5_API Value h5readatt(
    const Value &filename,
    const Value &location,
    const Value &attname,
    keel::ArrayRef<Value> opts = {},
    FsContext *fs = nullptr,
    keel::Allocator *mr = nullptr);

/// @brief Write or overwrite an attribute on an HDF5 object (`h5writeatt(filename, location, attname, attval)`).
/// @param filename  HDF5 file path (created if absent).
/// @param location  Target object path starting with `'/'`.
/// @param attname   Attribute name.
/// @param attval    Attribute value (numeric, logical, char, or string).
/// @param opts      Optional Name-Value parameters (`'TextEncoding'`).
/// @param fs        Filesystem session (`nullptr` uses native default).
/// @param mr        Memory resource (`nullptr` for process default).
NUMKIT_HDF5_API void h5writeatt(
    const Value &filename,
    const Value &location,
    const Value &attname,
    const Value &attval,
    keel::ArrayRef<Value> opts = {},
    FsContext *fs = nullptr,
    keel::Allocator *mr = nullptr);

/// @}

} // namespace numkit::hdf5
