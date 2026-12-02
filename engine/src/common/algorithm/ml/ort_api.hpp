#pragma once

// The subset of the ONNX Runtime C API that alphashape calls, declared against
// the library's stable binary interface so the engine never includes or links
// against ONNX Runtime. The library is loaded at run time (onnx_loader.hpp).
//
// The declarations below describe an interface: the opaque handle types, the
// numeric values of the enumerations we pass, and the position of each function
// pointer inside the OrtApi table (ONNX Runtime only ever appends to that table,
// so a position is valid for every API version we accept, 16 to 18).
//
// Interface notice -- ONNX Runtime is distributed under the MIT licence:
//
//   MIT License
//   Copyright (c) Microsoft Corporation
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define ALPHASHAPE_ORT_CALL __stdcall
#else
#define ALPHASHAPE_ORT_CALL
#endif

namespace alphashape::ort {

// Opaque handle types. Only ever used through pointers.
struct OrtEnv;
struct OrtStatus;
struct OrtMemoryInfo;
struct OrtSession;
struct OrtSessionOptions;
struct OrtValue;
struct OrtRunOptions;
struct OrtTypeInfo;
struct OrtTensorTypeAndShapeInfo;
struct OrtAllocator;

using OrtStatusPtr = OrtStatus*;

/// API versions this build accepts (ORT 1.16, 1.17, 1.18).
inline constexpr std::uint32_t kMinApiVersion = 16;
inline constexpr std::uint32_t kMaxApiVersion = 18;

// Enumeration values passed across the boundary.
inline constexpr int kLoggingWarning = 2;            // OrtLoggingLevel
inline constexpr int kGraphOptimizeAll = 99;         // GraphOptimizationLevel::ORT_ENABLE_ALL
inline constexpr int kElementFloat = 1;              // ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT
inline constexpr int kArenaAllocator = 1;            // OrtAllocatorType::OrtArenaAllocator
inline constexpr int kMemTypeDefault = 0;            // OrtMemType::OrtMemTypeDefault

/// The table returned by OrtApiBase::GetApi. It is a block of function pointers
/// whose order is fixed by the library; we reach the ones we use by slot.
struct OrtApi {
    enum Slot : std::size_t {
        GetErrorCode = 1,
        GetErrorMessage = 2,
        CreateEnv = 3,
        CreateSessionFromArray = 8,
        Run = 9,
        CreateSessionOptions = 10,
        SetSessionGraphOptimizationLevel = 23,
        SetIntraOpNumThreads = 24,
        SetInterOpNumThreads = 25,
        SessionGetInputCount = 30,
        SessionGetOutputCount = 31,
        SessionGetInputTypeInfo = 33,
        SessionGetOutputTypeInfo = 34,
        SessionGetInputName = 36,
        SessionGetOutputName = 37,
        CreateTensorWithDataAsOrtValue = 49,
        GetTensorMutableData = 51,
        CastTypeInfoToTensorInfo = 55,
        GetTensorElementType = 60,
        GetDimensionsCount = 61,
        GetDimensions = 62,
        GetTensorShapeElementCount = 64,
        GetTensorTypeAndShape = 65,
        CreateCpuMemoryInfo = 69,
        AllocatorFree = 76,
        GetAllocatorWithDefaultOptions = 78,
        ReleaseEnv = 92,
        ReleaseStatus = 93,
        ReleaseMemoryInfo = 94,
        ReleaseSession = 95,
        ReleaseValue = 96,
        ReleaseTypeInfo = 98,
        ReleaseTensorTypeAndShapeInfo = 99,
        ReleaseSessionOptions = 100,
        kSlotCount = 101,
    };

    // Storage for the slots we reach; the real table is longer, and is only ever
    // read through a pointer, never copied or sized by us.
    void* slots[kSlotCount];

    template <class Fn>
    Fn fn(Slot slot) const {
        return reinterpret_cast<Fn>(slots[slot]);
    }
};

/// What OrtGetApiBase returns.
struct OrtApiBase {
    const OrtApi*(ALPHASHAPE_ORT_CALL* GetApi)(std::uint32_t version);
    const char*(ALPHASHAPE_ORT_CALL* GetVersionString)();
};

using GetApiBaseFn = const OrtApiBase*(ALPHASHAPE_ORT_CALL*)();

// Signatures of the slots above.
using FnGetErrorMessage = const char*(ALPHASHAPE_ORT_CALL*)(const OrtStatus*);
using FnCreateEnv = OrtStatus*(ALPHASHAPE_ORT_CALL*)(int level, const char* log_id, OrtEnv** out);
using FnCreateSessionOptions = OrtStatus*(ALPHASHAPE_ORT_CALL*)(OrtSessionOptions** out);
using FnSetOptLevel = OrtStatus*(ALPHASHAPE_ORT_CALL*)(OrtSessionOptions*, int level);
using FnSetThreads = OrtStatus*(ALPHASHAPE_ORT_CALL*)(OrtSessionOptions*, int count);
using FnCreateSessionFromArray = OrtStatus*(ALPHASHAPE_ORT_CALL*)(
    const OrtEnv*, const void* data, std::size_t length, const OrtSessionOptions*, OrtSession** out);
using FnRun = OrtStatus*(ALPHASHAPE_ORT_CALL*)(OrtSession*, const OrtRunOptions*,
                                               const char* const* input_names,
                                               const OrtValue* const* inputs, std::size_t input_count,
                                               const char* const* output_names,
                                               std::size_t output_count, OrtValue** outputs);
using FnSessionCount = OrtStatus*(ALPHASHAPE_ORT_CALL*)(const OrtSession*, std::size_t* out);
using FnSessionTypeInfo = OrtStatus*(ALPHASHAPE_ORT_CALL*)(const OrtSession*, std::size_t index,
                                                           OrtTypeInfo** out);
using FnSessionName = OrtStatus*(ALPHASHAPE_ORT_CALL*)(const OrtSession*, std::size_t index,
                                                       OrtAllocator*, char** out);
using FnCreateTensorWithData = OrtStatus*(ALPHASHAPE_ORT_CALL*)(
    const OrtMemoryInfo*, void* data, std::size_t byte_length, const std::int64_t* shape,
    std::size_t shape_length, int element_type, OrtValue** out);
using FnGetTensorMutableData = OrtStatus*(ALPHASHAPE_ORT_CALL*)(OrtValue*, void** out);
using FnCastTypeInfo = OrtStatus*(ALPHASHAPE_ORT_CALL*)(const OrtTypeInfo*,
                                                        const OrtTensorTypeAndShapeInfo** out);
using FnGetElementType = OrtStatus*(ALPHASHAPE_ORT_CALL*)(const OrtTensorTypeAndShapeInfo*, int* out);
using FnGetDimensionsCount = OrtStatus*(ALPHASHAPE_ORT_CALL*)(const OrtTensorTypeAndShapeInfo*,
                                                              std::size_t* out);
using FnGetDimensions = OrtStatus*(ALPHASHAPE_ORT_CALL*)(const OrtTensorTypeAndShapeInfo*,
                                                         std::int64_t* dims, std::size_t count);
using FnGetElementCount = OrtStatus*(ALPHASHAPE_ORT_CALL*)(const OrtTensorTypeAndShapeInfo*,
                                                           std::size_t* out);
using FnGetTensorTypeAndShape = OrtStatus*(ALPHASHAPE_ORT_CALL*)(const OrtValue*,
                                                                 OrtTensorTypeAndShapeInfo** out);
using FnCreateCpuMemoryInfo = OrtStatus*(ALPHASHAPE_ORT_CALL*)(int allocator_type, int mem_type,
                                                               OrtMemoryInfo** out);
using FnAllocatorFree = OrtStatus*(ALPHASHAPE_ORT_CALL*)(OrtAllocator*, void*);
using FnGetDefaultAllocator = OrtStatus*(ALPHASHAPE_ORT_CALL*)(OrtAllocator** out);
template <class T>
using FnRelease = void(ALPHASHAPE_ORT_CALL*)(T*);

}  // namespace alphashape::ort
