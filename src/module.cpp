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

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions("hdf5", keel::ArrayRef<BuiltinEntry>(kHdf5HighEntries));
    ctx.registerFunctions("", keel::ArrayRef<BuiltinEntry>(kHdf5HighEntries));
    low::registerHdf5LowLevel(ctx);
}

} // namespace numkit::hdf5

#if !defined(NUMKIT_HDF5_STATIC)
extern "C" NUMKIT_PLUGIN_EXPORT bool numkit_plugin_init(numkit::PluginContext &ctx)
{
    if (ctx.abiVersion() != NUMKIT_PLUGIN_ABI_VERSION) {
        return false;
    }
    numkit::hdf5::install(ctx);
    return true;
}
#endif
