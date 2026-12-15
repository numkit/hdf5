// modules/hdf5/tests/cpp_api_test.cpp
//
// Engine-free C++20 Value library, VirtualFS, and LitePluginContext tests for <numkit/hdf5.hpp>.

#include <numkit/hdf5.hpp>
#include <numkit/sys/fs_context.hpp>
#include <numkit/sys/lite_context.hpp>
#include <numkit/sys/vfs.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/struct_ops.hpp>

#include <keel/array.h>
#include <keel/fs.h>
#include <keel/hash_map.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

#include <gtest/gtest.h>

namespace hdf5 = numkit::hdf5;
using numkit::Value;

namespace {

keel::String makeNativeTempH5Path(keel::StringRef fileName)
{
    auto tmpRes = keel::fs_temp_dir();
    keel::String dir = tmpRes.is_ok() ? keel::move(tmpRes.value()) : keel::String::from(".");
    return keel::path_join(dir.as_ref(), fileName);
}

struct TempFileCleanup {
    keel::String path;
    ~TempFileCleanup() noexcept { (void)keel::fs_remove(path.as_ref()); }
};

keel::UniquePtr<numkit::sys::CallbackFS> makeMemoryCallbackFs(
    keel::StringRef scheme,
    keel::HashMap<keel::String, keel::String> &store)
{
    return keel::make_unique<numkit::sys::CallbackFS>(
        scheme,
        [&store](keel::StringRef p) {
            if (const auto *v = store.get(keel::String::from(p))) {
                return v->clone();
            }
            return keel::String{};
        },
        [&store](keel::StringRef p, keel::StringRef content) {
            store.put(keel::String::from(p), keel::String::from(content));
        },
        [&store](keel::StringRef p) {
            return store.get(keel::String::from(p)) != nullptr;
        });
}

} // namespace

TEST(Hdf5CppApiTest, NativeFileRoundtripInfoDispAndAttributes)
{
    const keel::String filePath = makeNativeTempH5Path("numkit_hdf5_cpp_api_native.h5");
    (void)keel::fs_remove(filePath.as_ref());
    TempFileCleanup guard{filePath.clone()};

    const Value fVal = Value::fromString(filePath.as_ref());
    const Value dsVal = Value::fromString("/grp/mat");

    Value sz = Value::matrix(1u, 2u);
    sz.dataMut<keel::f64>()[0] = 2.0;
    sz.dataMut<keel::f64>()[1] = 3.0;
    Value chunk = Value::matrix(1u, 2u);
    chunk.dataMut<keel::f64>()[0] = 2.0;
    chunk.dataMut<keel::f64>()[1] = 3.0;

    Value createOpts[8] = {
        Value::fromString("Datatype"), Value::fromString("double"),
        Value::fromString("ChunkSize"), chunk,
        Value::fromString("Deflate"), Value::scalar(4.0),
        Value::fromString("FillValue"), Value::scalar(-7.5),
    };
    hdf5::h5create(fVal, dsVal, sz, keel::ArrayRef<Value>(createOpts, 8u));

    Value mat = Value::matrix(2u, 3u);
    for (keel::usize i = 0u; i < 6u; ++i) {
        mat.dataMut<keel::f64>()[i] = keel::as<keel::f64>(i + 1u) * 1.5;
    }
    hdf5::h5write(fVal, dsVal, mat);

    const Value got = hdf5::h5read(fVal, dsVal);
    EXPECT_EQ(got.dims().rows(), 2u);
    EXPECT_EQ(got.dims().cols(), 3u);
    for (keel::usize i = 0u; i < 6u; ++i) {
        EXPECT_DOUBLE_EQ(got.data<keel::f64>()[i], mat.data<keel::f64>()[i]);
    }

    Value start = Value::matrix(1u, 2u);
    start.dataMut<keel::f64>()[0] = 1.0;
    start.dataMut<keel::f64>()[1] = 2.0;
    Value count = Value::matrix(1u, 2u);
    count.dataMut<keel::f64>()[0] = 2.0;
    count.dataMut<keel::f64>()[1] = 2.0;
    Value readOpts[2] = {start, count};
    const Value sub = hdf5::h5read(fVal, dsVal, keel::ArrayRef<Value>(readOpts, 2u));
    EXPECT_EQ(sub.dims().rows(), 2u);
    EXPECT_EQ(sub.dims().cols(), 2u);
    EXPECT_DOUBLE_EQ(numkit::doubleElem(sub, 0u, 0u), numkit::doubleElem(mat, 0u, 1u));
    EXPECT_DOUBLE_EQ(numkit::doubleElem(sub, 1u, 1u), numkit::doubleElem(mat, 1u, 2u));

    hdf5::h5writeatt(fVal, Value::fromString("/"), Value::fromString("author"), Value::fromString("NumKit"));
    hdf5::h5writeatt(fVal, dsVal, Value::fromString("gain"), Value::scalar(2.25));
    const Value author = hdf5::h5readatt(fVal, Value::fromString("/"), Value::fromString("author"));
    const Value gain = hdf5::h5readatt(fVal, dsVal, Value::fromString("gain"));
    EXPECT_EQ(author.asStringRef(), "NumKit");
    EXPECT_DOUBLE_EQ(gain.toScalar(), 2.25);

    const Value info = hdf5::h5info(fVal, dsVal);
    EXPECT_EQ(numkit::structs::field(info, "Name").asStringRef(), "mat");
    EXPECT_DOUBLE_EQ(numkit::structs::field(info, "FillValue").toScalar(), -7.5);
    EXPECT_EQ(numkit::structs::field(numkit::structs::field(info, "Dataspace"), "Size").data<keel::f64>()[0], 2.0);
    EXPECT_EQ(numkit::structs::field(numkit::structs::field(info, "Dataspace"), "Size").data<keel::f64>()[1], 3.0);

    keel::String dispOut;
    Value dispOpts[2] = {dsVal, Value::fromString("simple")};
    hdf5::h5disp(
        fVal,
        [&dispOut](keel::StringRef text) { dispOut.append(text); },
        keel::ArrayRef<Value>(dispOpts, 2u));
    EXPECT_NE(dispOut.as_ref().find("Dataset 'mat'"), keel::kInvalidIndex);
}

TEST(Hdf5CppApiTest, CallbackFsVirtualFilesystemRoundtrip)
{
    keel::HashMap<keel::String, keel::String> memFiles;
    numkit::FsContext fsCtx;
    fsCtx.registerVirtualFS(makeMemoryCallbackFs("memh5", memFiles));

    const Value fVal = Value::fromString("memh5:/virtual_cpp.h5");
    const Value dsVal = Value::fromString("/vec");

    Value sz = Value::matrix(1u, 1u);
    sz.dataMut<keel::f64>()[0] = 4.0;
    Value createOpts[2] = {Value::fromString("Datatype"), Value::fromString("single")};
    hdf5::h5create(fVal, dsVal, sz, keel::ArrayRef<Value>(createOpts, 2u), &fsCtx);

    Value vec = Value::matrix(4u, 1u, numkit::ValueType::SINGLE);
    vec.dataMut<keel::f32>()[0] = 1.0f;
    vec.dataMut<keel::f32>()[1] = 2.0f;
    vec.dataMut<keel::f32>()[2] = 3.0f;
    vec.dataMut<keel::f32>()[3] = 4.0f;
    hdf5::h5write(fVal, dsVal, vec, {}, &fsCtx);
    hdf5::h5writeatt(fVal, dsVal, Value::fromString("units"), Value::fromString("m/s"), {}, &fsCtx);

    const Value gotVec = hdf5::h5read(fVal, dsVal, {}, &fsCtx);
    EXPECT_EQ(gotVec.type(), numkit::ValueType::SINGLE);
    EXPECT_EQ(gotVec.numel(), 4u);
    EXPECT_FLOAT_EQ(gotVec.data<keel::f32>()[2], 3.0f);

    const Value gotUnits = hdf5::h5readatt(fVal, dsVal, Value::fromString("units"), {}, &fsCtx);
    EXPECT_EQ(gotUnits.asStringRef(), "m/s");

    const Value info = hdf5::h5info(fVal, Value(), {}, &fsCtx);
    EXPECT_EQ(numkit::structs::field(info, "Name").asStringRef(), "/");

    keel::String dispOut;
    hdf5::h5disp(
        fVal,
        [&dispOut](keel::StringRef text) { dispOut.append(text); },
        {},
        &fsCtx);
    EXPECT_NE(dispOut.as_ref().find("Dataset 'vec'"), keel::kInvalidIndex);
}

TEST(Hdf5CppApiTest, LitePluginContextInstallAndLowLevelDispatch)
{
    const keel::String filePath = makeNativeTempH5Path("numkit_hdf5_lite_ctx.h5");
    (void)keel::fs_remove(filePath.as_ref());
    TempFileCleanup guard{filePath.clone()};

    numkit::sys::LitePluginContext ctx;
    hdf5::install(ctx);

    EXPECT_TRUE(ctx.hasFunction("hdf5", "h5create"));
    EXPECT_TRUE(ctx.hasFunction("", "h5create"));
    EXPECT_TRUE(ctx.hasFunction("", "H5F.create"));
    EXPECT_TRUE(ctx.hasFunction("", "H5ML.get_constant_value"));

    Value sz = Value::matrix(1u, 2u);
    sz.dataMut<keel::f64>()[0] = 2.0;
    sz.dataMut<keel::f64>()[1] = 2.0;
    Value createArgs[3] = {
        Value::fromString(filePath.as_ref()),
        Value::fromString("/lite"),
        sz,
    };
    ctx.invoke("hdf5", "h5create", keel::ArrayRef<Value>(createArgs, 3u), 0u, {});

    Value constArgs[1] = {Value::fromString("H5F_ACC_TRUNC")};
    Value constOut;
    ctx.invoke("", "H5ML.get_constant_value", keel::ArrayRef<Value>(constArgs, 1u), 1u,
               keel::MutArrayRef<Value>(&constOut, 1u));
    EXPECT_DOUBLE_EQ(constOut.toScalar(), 2.0);

    const keel::String lowPath = makeNativeTempH5Path("numkit_hdf5_lite_low.h5");
    (void)keel::fs_remove(lowPath.as_ref());
    TempFileCleanup lowGuard{lowPath.clone()};

    Value fCreateArgs[2] = {
        Value::fromString(lowPath.as_ref()),
        Value::fromString("H5F_ACC_TRUNC"),
    };
    Value fid;
    ctx.invoke("", "H5F.create", keel::ArrayRef<Value>(fCreateArgs, 2u), 1u, keel::MutArrayRef<Value>(&fid, 1u));
    EXPECT_TRUE(fid.isObject());

    Value isValidOut;
    ctx.invoke("", "H5I.is_valid", keel::ArrayRef<Value>(&fid, 1u), 1u, keel::MutArrayRef<Value>(&isValidOut, 1u));
    EXPECT_TRUE(isValidOut.toBool());

    ctx.invoke("", "H5F.close", keel::ArrayRef<Value>(&fid, 1u), 0u, {});
    ctx.invoke("", "H5I.is_valid", keel::ArrayRef<Value>(&fid, 1u), 1u, keel::MutArrayRef<Value>(&isValidOut, 1u));
    EXPECT_FALSE(isValidOut.toBool());
}
