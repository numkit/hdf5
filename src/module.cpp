// src/module.cpp
//
// Registration table and dynamic plugin entry point for numkit_hdf5.

#include <keel/ref.h>

#include <numkit/hdf5.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

#include "hdf5_low_registry.hpp"
#include "hdf5_vfs.hpp"

namespace numkit::hdf5 {

namespace {

FsContext *ctxFsMut(PluginContext *ctx) noexcept
{
    return ctx ? ctx->fsContextMutPtr() : nullptr;
}

Value rt_h5info(const Value &filename, const Value &location, keel::ArrayRef<Value> opts,
                PluginContext *ctx, keel::Allocator *mr)
{
    return h5info(filename, location, opts, ctxFsMut(ctx), detail::ctxAlloc(ctx, mr));
}

void rt_h5disp(const Value &filename, keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    h5disp(
        filename,
        [ctx](keel::StringRef text) {
            if (ctx) ctx->outputText(text);
        },
        opts, ctxFsMut(ctx), detail::ctxAlloc(ctx, mr));
}

void rt_h5create(const Value &filename, const Value &dset, const Value &sz,
                 keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    h5create(filename, dset, sz, opts, ctxFsMut(ctx), detail::ctxAlloc(ctx, mr));
}

Value rt_h5read(const Value &filename, const Value &dset, keel::ArrayRef<Value> opts,
                PluginContext *ctx, keel::Allocator *mr)
{
    return h5read(filename, dset, opts, ctxFsMut(ctx), detail::ctxAlloc(ctx, mr));
}

void rt_h5write(const Value &filename, const Value &dset, const Value &data,
                keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    h5write(filename, dset, data, opts, ctxFsMut(ctx), detail::ctxAlloc(ctx, mr));
}

Value rt_h5readatt(const Value &filename, const Value &location, const Value &attname,
                   keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    return h5readatt(filename, location, attname, opts, ctxFsMut(ctx), detail::ctxAlloc(ctx, mr));
}

void rt_h5writeatt(const Value &filename, const Value &location, const Value &attname, const Value &attval,
                   keel::ArrayRef<Value> opts, PluginContext *ctx, keel::Allocator *mr)
{
    h5writeatt(filename, location, attname, attval, opts, ctxFsMut(ctx), detail::ctxAlloc(ctx, mr));
}

constexpr BuiltinEntry kHdf5HighEntries[] = {
    sys::entry<"h5info",     &rt_h5info,     1u>(),
    sys::entry<"h5disp",     &rt_h5disp,     1u>(),
    sys::entry<"h5create",   &rt_h5create,   3u>(),
    sys::entry<"h5read",     &rt_h5read,     2u>(),
    sys::entry<"h5write",    &rt_h5write,    3u>(),
    sys::entry<"h5readatt",  &rt_h5readatt,  3u>(),
    sys::entry<"h5writeatt", &rt_h5writeatt, 4u>(),
};

constexpr HelpItem kHdf5Help[] = {
    {"h5info", "h5info(FILENAME, [LOC])", "Inspect HDF5 file structure and datasets"},
    {"h5disp", "h5disp(FILENAME)", "Display HDF5 file hierarchy"},
    {"h5create", "h5create(FILENAME, DATASET, SIZE)", "Create HDF5 dataset"},
    {"h5read", "h5read(FILENAME, DATASET)", "Read data from HDF5 dataset"},
    {"h5write", "h5write(FILENAME, DATASET, DATA)", "Write data to HDF5 dataset"},
    {"h5readatt", "h5readatt(FILENAME, LOC, ATT)", "Read HDF5 attribute"},
    {"h5writeatt", "h5writeatt(FILENAME, LOC, ATT, VAL)", "Write HDF5 attribute"},
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions("hdf5", keel::ArrayRef<BuiltinEntry>(kHdf5HighEntries));
    ctx.registerFunctions("", keel::ArrayRef<BuiltinEntry>(kHdf5HighEntries));
    low::registerHdf5LowLevel(ctx);
    ctx.registerHelpTopic("hdf5", "Hierarchical Data Format 5 (HDF5) I/O.",
                          false, keel::ArrayRef<HelpItem>(kHdf5Help));
}

} // namespace numkit::hdf5

#if !defined(NUMKIT_HDF5_STATIC)
extern "C" NUMKIT_PLUGIN_EXPORT keel::u32 numkit_plugin_abi_version() noexcept
{
    return NUMKIT_PLUGIN_ABI_VERSION;
}

extern "C" NUMKIT_PLUGIN_EXPORT bool numkit_plugin_init(numkit::PluginContext &ctx)
{
    if (ctx.abiVersion() != NUMKIT_PLUGIN_ABI_VERSION) {
        return false;
    }
    numkit::hdf5::install(ctx);
    return true;
}
#endif
