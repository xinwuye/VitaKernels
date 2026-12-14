#include <torch/extension.h>

#include <c10/core/InferenceMode.h>
#include <torch/csrc/autograd/python_variable.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if VITAKERNELS_WITH_CUDA
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#endif

namespace py = pybind11;

namespace {

constexpr std::size_t kModeTokenBytes = 32;
constexpr std::size_t kCollectionTokenBytes = 32;
constexpr std::size_t kMacKeyBytes = 32;
constexpr std::array<std::uint8_t, 8> kPacketMagic = {
    'S', 'K', 'P', 'E', 'R', 'F', '0', '8'};
constexpr std::uint32_t kPacketVersion = 2;

struct StoredPerformanceResult {
  std::string mode;
  double elapsed_ms = 0.0;
  std::vector<std::uint8_t> payload;
};

struct RegisteredPerformanceInvocation {
  std::string mode;
  std::uint32_t forward_count = 1;
  std::int64_t guard_case_index = -1;
};

struct PerformanceResultGroup {
  std::array<std::uint8_t, kMacKeyBytes> mac_key{};
  std::vector<std::string> mode_tokens;
};

std::unordered_map<std::string, RegisteredPerformanceInvocation>
    performance_mode_tokens;
std::unordered_map<std::string, StoredPerformanceResult> performance_results;
std::unordered_map<std::string, PerformanceResultGroup> performance_result_groups;
bool performance_plan_registered = false;

py::object call_model(const py::object& model, const py::tuple& inputs) {
  PyObject* result = PyObject_CallObject(model.ptr(), inputs.ptr());
  if (result == nullptr) {
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::object>(result);
}

py::object output_metadata(const py::handle& value) {
  py::dict node;
  if (THPVariable_CheckExact(value.ptr())) {
    const at::Tensor& tensor = THPVariable_Unpack(value.ptr());
    py::list shape;
    for (const int64_t size : tensor.sizes()) {
      shape.append(py::int_(size));
    }
    node["kind"] = "tensor";
    node["shape"] = std::move(shape);
    node["dtype"] = std::string(c10::toString(tensor.scalar_type()));
    node["device"] = tensor.device().str();
    return std::move(node);
  }
  if (THPVariable_Check(value.ptr())) {
    throw std::invalid_argument(
        "Tensor subclasses are not allowed in model outputs");
  }
  if (PyDict_CheckExact(value.ptr())) {
    py::dict fields;
    for (const auto& item : py::reinterpret_borrow<py::dict>(value)) {
      fields[item.first] = output_metadata(item.second);
    }
    node["kind"] = "dict";
    node["fields"] = std::move(fields);
    return std::move(node);
  }
  if (PyTuple_CheckExact(value.ptr())) {
    py::list items;
    for (const auto& item : py::reinterpret_borrow<py::tuple>(value)) {
      items.append(output_metadata(item));
    }
    node["kind"] = "tuple";
    node["items"] = std::move(items);
    return std::move(node);
  }
  if (PyList_CheckExact(value.ptr())) {
    py::list items;
    for (const auto& item : py::reinterpret_borrow<py::list>(value)) {
      items.append(output_metadata(item));
    }
    node["kind"] = "list";
    node["items"] = std::move(items);
    return std::move(node);
  }
  if (value.is_none()) {
    node["kind"] = "none";
    return std::move(node);
  }
  if (PyBool_Check(value.ptr())) {
    node["kind"] = "scalar";
    node["type"] = "bool";
    return std::move(node);
  }
  if (PyLong_CheckExact(value.ptr())) {
    node["kind"] = "scalar";
    node["type"] = "int";
    return std::move(node);
  }
  if (PyFloat_CheckExact(value.ptr())) {
    node["kind"] = "scalar";
    node["type"] = "float";
    return std::move(node);
  }
  if (PyUnicode_CheckExact(value.ptr())) {
    node["kind"] = "scalar";
    node["type"] = "str";
    return std::move(node);
  }
  if (PyBytes_CheckExact(value.ptr())) {
    node["kind"] = "scalar";
    node["type"] = "bytes";
    return std::move(node);
  }
  throw std::invalid_argument(
      "Unsupported model output type in trusted metadata traversal: " +
      py::str(value.get_type()).cast<std::string>());
}

py::object freeze_output(const py::handle& value) {
  if (THPVariable_CheckExact(value.ptr())) {
    const at::Tensor& tensor = THPVariable_Unpack(value.ptr());
    return py::cast(tensor.detach().clone());
  }
  if (THPVariable_Check(value.ptr())) {
    throw std::invalid_argument(
        "Tensor subclasses are not allowed in model outputs");
  }
  if (PyDict_CheckExact(value.ptr())) {
    py::dict frozen;
    for (const auto& item : py::reinterpret_borrow<py::dict>(value)) {
      frozen[item.first] = freeze_output(item.second);
    }
    return std::move(frozen);
  }
  if (PyTuple_CheckExact(value.ptr())) {
    const py::tuple source = py::reinterpret_borrow<py::tuple>(value);
    py::tuple frozen(source.size());
    for (py::ssize_t index = 0; index < source.size(); ++index) {
      frozen[index] = freeze_output(source[index]);
    }
    return std::move(frozen);
  }
  if (PyList_CheckExact(value.ptr())) {
    py::list frozen;
    for (const auto& item : py::reinterpret_borrow<py::list>(value)) {
      frozen.append(freeze_output(item));
    }
    return std::move(frozen);
  }
  if (
      value.is_none() || PyBool_Check(value.ptr()) || PyLong_CheckExact(value.ptr()) ||
      PyFloat_CheckExact(value.ptr()) || PyUnicode_CheckExact(value.ptr()) ||
      PyBytes_CheckExact(value.ptr())) {
    return py::reinterpret_borrow<py::object>(value);
  }
  throw std::invalid_argument(
      "Unsupported model output type in trusted freeze traversal: " +
      py::str(value.get_type()).cast<std::string>());
}

void validate_output_tree_exact(const py::handle& value) {
  if (THPVariable_CheckExact(value.ptr())) {
    return;
  }
  if (THPVariable_Check(value.ptr())) {
    throw std::invalid_argument(
        "Tensor subclasses are not allowed in model outputs");
  }
  if (PyDict_CheckExact(value.ptr())) {
    for (const auto& item : py::reinterpret_borrow<py::dict>(value)) {
      const py::handle key = item.first;
      if (!(
              key.is_none() || PyBool_Check(key.ptr()) ||
              PyLong_CheckExact(key.ptr()) || PyFloat_CheckExact(key.ptr()) ||
              PyUnicode_CheckExact(key.ptr()) || PyBytes_CheckExact(key.ptr()))) {
        throw std::invalid_argument(
            "Model output dictionaries require primitive exact-type keys");
      }
      validate_output_tree_exact(item.second);
    }
    return;
  }
  if (PyTuple_CheckExact(value.ptr())) {
    for (const auto& item : py::reinterpret_borrow<py::tuple>(value)) {
      validate_output_tree_exact(item);
    }
    return;
  }
  if (PyList_CheckExact(value.ptr())) {
    for (const auto& item : py::reinterpret_borrow<py::list>(value)) {
      validate_output_tree_exact(item);
    }
    return;
  }
  if (
      value.is_none() || PyBool_Check(value.ptr()) ||
      PyLong_CheckExact(value.ptr()) || PyFloat_CheckExact(value.ptr()) ||
      PyUnicode_CheckExact(value.ptr()) || PyBytes_CheckExact(value.ptr())) {
    return;
  }
  throw std::invalid_argument(
      "Model outputs require exact Tensor and built-in container/scalar types");
}

template <typename Integer>
void append_little_endian(std::vector<std::uint8_t>& output, Integer value) {
  using Unsigned = std::make_unsigned_t<Integer>;
  Unsigned bits = static_cast<Unsigned>(value);
  for (std::size_t index = 0; index < sizeof(Integer); ++index) {
    output.push_back(static_cast<std::uint8_t>((bits >> (8 * index)) & 0xFF));
  }
}

void append_double(std::vector<std::uint8_t>& output, double value) {
  static_assert(sizeof(double) == sizeof(std::uint64_t));
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  append_little_endian(output, bits);
}

void append_raw(
    std::vector<std::uint8_t>& output,
    const void* data,
    std::size_t size) {
  if (size == 0) {
    return;
  }
  const auto* first = static_cast<const std::uint8_t*>(data);
  output.insert(output.end(), first, first + size);
}

void append_text(std::vector<std::uint8_t>& output, const std::string& value) {
  if (value.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error("Performance packet text field is too large");
  }
  append_little_endian(output, static_cast<std::uint32_t>(value.size()));
  append_raw(output, value.data(), value.size());
}

std::string exact_unicode(const py::handle& value) {
  Py_ssize_t size = 0;
  const char* data = PyUnicode_AsUTF8AndSize(value.ptr(), &size);
  if (data == nullptr) {
    throw py::error_already_set();
  }
  return std::string(data, static_cast<std::size_t>(size));
}

std::string exact_bytes(const py::handle& value) {
  char* data = nullptr;
  Py_ssize_t size = 0;
  if (PyBytes_AsStringAndSize(value.ptr(), &data, &size) != 0) {
    throw py::error_already_set();
  }
  return std::string(data, static_cast<std::size_t>(size));
}

std::vector<std::uint8_t> encode_dictionary_key(const py::handle& value) {
  std::vector<std::uint8_t> encoded;
  if (value.is_none()) {
    encoded.push_back(0);
  } else if (PyBool_Check(value.ptr())) {
    encoded.push_back(1);
    encoded.push_back(value.ptr() == Py_True ? 1 : 0);
  } else if (PyLong_CheckExact(value.ptr())) {
    encoded.push_back(2);
    append_text(encoded, py::str(value).cast<std::string>());
  } else if (PyFloat_CheckExact(value.ptr())) {
    encoded.push_back(3);
    append_double(encoded, PyFloat_AS_DOUBLE(value.ptr()));
  } else if (PyUnicode_CheckExact(value.ptr())) {
    encoded.push_back(4);
    append_text(encoded, exact_unicode(value));
  } else if (PyBytes_CheckExact(value.ptr())) {
    encoded.push_back(5);
    const std::string bytes = exact_bytes(value);
    append_little_endian(encoded, static_cast<std::uint64_t>(bytes.size()));
    append_raw(encoded, bytes.data(), bytes.size());
  } else {
    throw std::invalid_argument(
        "Model output dictionaries require primitive exact-type keys");
  }
  return encoded;
}

void encode_output_tree(
    const py::handle& value,
    bool include_values,
    std::vector<std::uint8_t>& encoded) {
  if (THPVariable_CheckExact(value.ptr())) {
    const at::Tensor& tensor = THPVariable_Unpack(value.ptr());
    if (tensor.layout() != c10::kStrided) {
      throw std::invalid_argument(
          "Native performance packets support only strided output tensors");
    }
    encoded.push_back(1);
    append_text(encoded, std::string(c10::toString(tensor.scalar_type())));
    append_text(encoded, tensor.device().str());
    if (tensor.dim() > std::numeric_limits<std::uint16_t>::max()) {
      throw std::overflow_error("Output tensor rank exceeds packet limits");
    }
    append_little_endian(encoded, static_cast<std::uint16_t>(tensor.dim()));
    for (const std::int64_t size : tensor.sizes()) {
      append_little_endian(encoded, size);
    }
    if (include_values) {
      const at::Tensor logical = tensor.detach().cpu().contiguous();
      const std::uint64_t byte_count =
          static_cast<std::uint64_t>(logical.numel()) * logical.element_size();
      append_little_endian(encoded, byte_count);
      append_raw(
          encoded,
          byte_count == 0 ? nullptr : logical.data_ptr(),
          static_cast<std::size_t>(byte_count));
    }
    return;
  }
  if (THPVariable_Check(value.ptr())) {
    throw std::invalid_argument(
        "Tensor subclasses are not allowed in model outputs");
  }
  if (PyDict_CheckExact(value.ptr())) {
    encoded.push_back(2);
    const py::dict dictionary = py::reinterpret_borrow<py::dict>(value);
    if (dictionary.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("Output dictionary exceeds packet limits");
    }
    struct EncodedItem {
      std::vector<std::uint8_t> key;
      py::object value;
    };
    std::vector<EncodedItem> items;
    items.reserve(dictionary.size());
    for (const auto& item : dictionary) {
      items.push_back(
          {encode_dictionary_key(item.first),
           py::reinterpret_borrow<py::object>(item.second)});
    }
    std::sort(
        items.begin(),
        items.end(),
        [](const EncodedItem& first, const EncodedItem& second) {
          return first.key < second.key;
        });
    append_little_endian(encoded, static_cast<std::uint32_t>(items.size()));
    for (const auto& item : items) {
      append_raw(encoded, item.key.data(), item.key.size());
      encode_output_tree(item.value, include_values, encoded);
    }
    return;
  }
  if (PyTuple_CheckExact(value.ptr()) || PyList_CheckExact(value.ptr())) {
    const bool is_tuple = PyTuple_CheckExact(value.ptr());
    encoded.push_back(is_tuple ? 3 : 4);
    const py::sequence sequence = py::reinterpret_borrow<py::sequence>(value);
    if (sequence.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::overflow_error("Output sequence exceeds packet limits");
    }
    append_little_endian(encoded, static_cast<std::uint32_t>(sequence.size()));
    for (const auto& item : sequence) {
      encode_output_tree(item, include_values, encoded);
    }
    return;
  }
  if (value.is_none()) {
    encoded.push_back(0);
    return;
  }
  if (PyBool_Check(value.ptr())) {
    encoded.push_back(5);
    if (include_values) {
      encoded.push_back(value.ptr() == Py_True ? 1 : 0);
    }
    return;
  }
  if (PyLong_CheckExact(value.ptr())) {
    encoded.push_back(6);
    if (include_values) {
      append_text(encoded, py::str(value).cast<std::string>());
    }
    return;
  }
  if (PyFloat_CheckExact(value.ptr())) {
    encoded.push_back(7);
    if (include_values) {
      append_double(encoded, PyFloat_AS_DOUBLE(value.ptr()));
    }
    return;
  }
  if (PyUnicode_CheckExact(value.ptr())) {
    encoded.push_back(8);
    if (include_values) {
      append_text(encoded, exact_unicode(value));
    }
    return;
  }
  if (PyBytes_CheckExact(value.ptr())) {
    encoded.push_back(9);
    if (include_values) {
      const std::string bytes = exact_bytes(value);
      append_little_endian(encoded, static_cast<std::uint64_t>(bytes.size()));
      append_raw(encoded, bytes.data(), bytes.size());
    }
    return;
  }
  throw std::invalid_argument(
      "Model outputs require exact Tensor and built-in container/scalar types");
}

std::uint64_t rotate_left(std::uint64_t value, int shift) {
  return (value << shift) | (value >> (64 - shift));
}

std::uint64_t load_little_endian_64(const std::uint8_t* data) {
  std::uint64_t value = 0;
  for (int index = 0; index < 8; ++index) {
    value |= static_cast<std::uint64_t>(data[index]) << (8 * index);
  }
  return value;
}

std::uint64_t siphash24(
    const std::array<std::uint8_t, 16>& key,
    const std::vector<std::uint8_t>& message) {
  const std::uint64_t key0 = load_little_endian_64(key.data());
  const std::uint64_t key1 = load_little_endian_64(key.data() + 8);
  std::uint64_t value0 = 0x736f6d6570736575ULL ^ key0;
  std::uint64_t value1 = 0x646f72616e646f6dULL ^ key1;
  std::uint64_t value2 = 0x6c7967656e657261ULL ^ key0;
  std::uint64_t value3 = 0x7465646279746573ULL ^ key1;
  const auto sip_round = [&]() {
    value0 += value1;
    value1 = rotate_left(value1, 13) ^ value0;
    value0 = rotate_left(value0, 32);
    value2 += value3;
    value3 = rotate_left(value3, 16) ^ value2;
    value0 += value3;
    value3 = rotate_left(value3, 21) ^ value0;
    value2 += value1;
    value1 = rotate_left(value1, 17) ^ value2;
    value2 = rotate_left(value2, 32);
  };

  const std::size_t complete_bytes = message.size() - (message.size() % 8);
  for (std::size_t offset = 0; offset < complete_bytes; offset += 8) {
    const std::uint64_t block = load_little_endian_64(message.data() + offset);
    value3 ^= block;
    sip_round();
    sip_round();
    value0 ^= block;
  }
  std::uint64_t tail = static_cast<std::uint64_t>(message.size()) << 56;
  for (std::size_t index = complete_bytes; index < message.size(); ++index) {
    tail |= static_cast<std::uint64_t>(message[index])
        << (8 * (index - complete_bytes));
  }
  value3 ^= tail;
  sip_round();
  sip_round();
  value0 ^= tail;
  value2 ^= 0xff;
  sip_round();
  sip_round();
  sip_round();
  sip_round();
  return value0 ^ value1 ^ value2 ^ value3;
}

void append_packet_tag(
    std::vector<std::uint8_t>& packet,
    const std::array<std::uint8_t, kMacKeyBytes>& key) {
  std::array<std::uint8_t, 16> first_key{};
  std::array<std::uint8_t, 16> second_key{};
  std::copy_n(key.begin(), 16, first_key.begin());
  std::copy_n(key.begin() + 16, 16, second_key.begin());
  const std::uint64_t first_tag = siphash24(first_key, packet);
  const std::uint64_t second_tag = siphash24(second_key, packet);
  append_little_endian(packet, first_tag);
  append_little_endian(packet, second_tag);
}

#if VITAKERNELS_WITH_CUDA
void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(operation) + " failed: " + cudaGetErrorString(status));
  }
}

class CudaEvent {
 public:
  CudaEvent() { check_cuda(cudaEventCreate(&event_), "cudaEventCreate"); }

  ~CudaEvent() {
    if (event_ != nullptr) {
      cudaEventDestroy(event_);
    }
  }

  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;

  cudaEvent_t get() const { return event_; }

 private:
  cudaEvent_t event_ = nullptr;
};

void require_active_device(int device_index) {
  int active_device = -1;
  check_cuda(cudaGetDevice(&active_device), "cudaGetDevice");
  if (active_device != device_index) {
    throw std::runtime_error(
        "Candidate forward changed the active CUDA device from " +
        std::to_string(device_index) + " to " +
        std::to_string(active_device));
  }
}
#endif

py::tuple execute_mode(
    const py::object& model,
    const py::tuple& inputs,
    const std::string& mode,
    int device_index) {
  if (mode != "warmup" && mode != "scored" && mode != "guard") {
    throw std::invalid_argument("Unknown native execution mode: " + mode);
  }

  c10::InferenceMode inference_guard(true);
  py::object elapsed = py::none();
  py::object metadata = py::none();
  py::object frozen = py::none();

#if VITAKERNELS_WITH_CUDA
  if (device_index < 0) {
    throw std::invalid_argument("CUDA execution requires a non-negative device index");
  }
  check_cuda(cudaSetDevice(device_index), "cudaSetDevice");
  check_cuda(
      cudaDeviceSynchronize(),
      "cudaDeviceSynchronize before forward");
  const c10::cuda::CUDAStream stream =
      c10::cuda::getCurrentCUDAStream(device_index);

  CudaEvent start;
  CudaEvent end;
  check_cuda(
      cudaEventRecord(start.get(), stream.stream()),
      "cudaEventRecord(start)");
  check_cuda(cudaEventSynchronize(start.get()), "cudaEventSynchronize(start)");

  py::object output = call_model(model, inputs);
  require_active_device(device_index);
  const c10::cuda::CUDAStream active_stream =
      c10::cuda::getCurrentCUDAStream(device_index);
  if (active_stream.stream() != stream.stream()) {
    throw std::runtime_error(
        "Candidate forward returned on a different current CUDA stream");
  }

  if (mode == "guard") {
    frozen = freeze_output(output);
  }
  check_cuda(
      cudaDeviceSynchronize(),
      "cudaDeviceSynchronize after forward");
  check_cuda(
      cudaEventRecord(end.get(), stream.stream()),
      "cudaEventRecord(end)");
  check_cuda(cudaEventSynchronize(end.get()), "cudaEventSynchronize(end)");
  if (mode == "scored") {
    float elapsed_ms = 0.0F;
    check_cuda(
        cudaEventElapsedTime(&elapsed_ms, start.get(), end.get()),
        "cudaEventElapsedTime");
    if (!std::isfinite(elapsed_ms) || elapsed_ms < 0.0F) {
      throw std::runtime_error("CUDA event timer produced an invalid duration");
    }
    elapsed = py::float_(elapsed_ms);
    metadata = output_metadata(output);
  }
#else
  if (device_index != -1) {
    throw std::invalid_argument("CPU execution requires device_index=-1");
  }
  const auto started = std::chrono::steady_clock::now();
  py::object output = call_model(model, inputs);
  const auto ended = std::chrono::steady_clock::now();
  if (mode == "scored") {
    const std::chrono::duration<double, std::milli> duration = ended - started;
    elapsed = py::float_(duration.count());
    metadata = output_metadata(output);
  } else if (mode == "guard") {
    frozen = freeze_output(output);
  }
#endif

  py::tuple result(3);
  result[0] = std::move(elapsed);
  result[1] = std::move(metadata);
  result[2] = std::move(frozen);
  return result;
}

py::tuple execute_window_mode(
    const py::object& model,
    const py::tuple& input_batches,
    const std::string& mode,
    std::int64_t guard_case_index,
    int device_index) {
  if (mode != "warmup" && mode != "scored" && mode != "guard") {
    throw std::invalid_argument("Unknown native execution mode: " + mode);
  }
  if (input_batches.size() == 0) {
    throw std::invalid_argument("Native timing windows require at least one forward");
  }
  if (mode == "guard") {
    if (guard_case_index < 0 || guard_case_index >= input_batches.size()) {
      throw std::invalid_argument("Guard case index is outside the timing window");
    }
  } else if (guard_case_index != -1) {
    throw std::invalid_argument("Only guard windows may define a guard case index");
  }

  c10::InferenceMode inference_guard(true);
  py::object elapsed = py::none();
  py::object metadata = py::none();
  py::object frozen = py::none();
  py::list scored_metadata;

#if VITAKERNELS_WITH_CUDA
  if (device_index < 0) {
    throw std::invalid_argument("CUDA execution requires a non-negative device index");
  }
  check_cuda(cudaSetDevice(device_index), "cudaSetDevice");
  check_cuda(
      cudaDeviceSynchronize(),
      "cudaDeviceSynchronize before forward window");
  const c10::cuda::CUDAStream stream =
      c10::cuda::getCurrentCUDAStream(device_index);
  CudaEvent start;
  CudaEvent end;
  check_cuda(
      cudaEventRecord(start.get(), stream.stream()),
      "cudaEventRecord(start)");
  check_cuda(cudaEventSynchronize(start.get()), "cudaEventSynchronize(start)");

  for (py::ssize_t index = 0; index < input_batches.size(); ++index) {
    const py::tuple inputs = py::cast<py::tuple>(input_batches[index]);
    py::object output = call_model(model, inputs);
    require_active_device(device_index);
    const c10::cuda::CUDAStream active_stream =
        c10::cuda::getCurrentCUDAStream(device_index);
    if (active_stream.stream() != stream.stream()) {
      throw std::runtime_error(
          "Candidate forward returned on a different current CUDA stream");
    }
    validate_output_tree_exact(output);
    if (mode == "scored") {
      scored_metadata.append(output_metadata(output));
    } else if (mode == "guard" && index == guard_case_index) {
      frozen = freeze_output(output);
    }
  }
  check_cuda(
      cudaDeviceSynchronize(),
      "cudaDeviceSynchronize after forward window");
  check_cuda(
      cudaEventRecord(end.get(), stream.stream()),
      "cudaEventRecord(end)");
  check_cuda(cudaEventSynchronize(end.get()), "cudaEventSynchronize(end)");
  if (mode == "scored") {
    float elapsed_ms = 0.0F;
    check_cuda(
        cudaEventElapsedTime(&elapsed_ms, start.get(), end.get()),
        "cudaEventElapsedTime");
    if (!std::isfinite(elapsed_ms) || elapsed_ms <= 0.0F) {
      throw std::runtime_error("CUDA event timer produced an invalid duration");
    }
    elapsed = py::float_(elapsed_ms / input_batches.size());
    metadata = std::move(scored_metadata);
  }
#else
  if (device_index != -1) {
    throw std::invalid_argument("CPU execution requires device_index=-1");
  }
  const auto started = std::chrono::steady_clock::now();
  for (py::ssize_t index = 0; index < input_batches.size(); ++index) {
    const py::tuple inputs = py::cast<py::tuple>(input_batches[index]);
    py::object output = call_model(model, inputs);
    validate_output_tree_exact(output);
    if (mode == "scored") {
      scored_metadata.append(output_metadata(output));
    } else if (mode == "guard" && index == guard_case_index) {
      frozen = freeze_output(output);
    }
  }
  const auto ended = std::chrono::steady_clock::now();
  if (mode == "scored") {
    const std::chrono::duration<double, std::milli> duration = ended - started;
    elapsed = py::float_(duration.count() / input_batches.size());
    metadata = std::move(scored_metadata);
  }
#endif

  py::tuple result(3);
  result[0] = std::move(elapsed);
  result[1] = std::move(metadata);
  result[2] = std::move(frozen);
  return result;
}

void register_performance_plan(
    const py::list& mode_entries,
    const py::list& group_entries) {
  if (performance_plan_registered) {
    throw std::runtime_error("The performance plan was already registered");
  }

  std::unordered_map<std::string, RegisteredPerformanceInvocation> new_modes;
  for (const auto& entry_handle : mode_entries) {
    const py::tuple entry = py::cast<py::tuple>(entry_handle);
    if (entry.size() != 4) {
      throw std::invalid_argument(
          "Every performance mode entry requires token, mode, forward-count, "
          "and guard-index fields");
    }
    const std::string token = py::cast<py::bytes>(entry[0]);
    const std::string mode = py::cast<std::string>(entry[1]);
    const std::int64_t forward_count = py::cast<std::int64_t>(entry[2]);
    const std::int64_t guard_case_index = py::cast<std::int64_t>(entry[3]);
    if (token.size() != kModeTokenBytes) {
      throw std::invalid_argument("Performance mode tokens must contain 32 bytes");
    }
    if (mode != "warmup" && mode != "scored" && mode != "guard") {
      throw std::invalid_argument("Invalid registered performance mode: " + mode);
    }
    if (
        forward_count <= 0 ||
        forward_count > std::numeric_limits<std::uint32_t>::max()) {
      throw std::invalid_argument("Performance forward counts must be positive");
    }
    if (mode == "guard") {
      if (guard_case_index < 0 || guard_case_index >= forward_count) {
        throw std::invalid_argument(
            "Guard case indices must identify one forward in the window");
      }
    } else if (guard_case_index != -1) {
      throw std::invalid_argument(
          "Only guard invocations may define a guard case index");
    }
    RegisteredPerformanceInvocation invocation;
    invocation.mode = mode;
    invocation.forward_count = static_cast<std::uint32_t>(forward_count);
    invocation.guard_case_index = guard_case_index;
    if (!new_modes.emplace(token, std::move(invocation)).second) {
      throw std::invalid_argument("Duplicate performance mode token");
    }
  }

  std::unordered_map<std::string, PerformanceResultGroup> new_groups;
  std::unordered_set<std::string> grouped_tokens;
  for (const auto& entry_handle : group_entries) {
    const py::tuple entry = py::cast<py::tuple>(entry_handle);
    if (entry.size() != 3) {
      throw std::invalid_argument(
          "Every performance result group requires collection token, MAC key, "
          "and mode-token fields");
    }
    const std::string collection_token = py::cast<py::bytes>(entry[0]);
    const std::string mac_key = py::cast<py::bytes>(entry[1]);
    const py::list tokens = py::cast<py::list>(entry[2]);
    if (collection_token.size() != kCollectionTokenBytes) {
      throw std::invalid_argument("Collection tokens must contain 32 bytes");
    }
    if (mac_key.size() != kMacKeyBytes) {
      throw std::invalid_argument("Performance MAC keys must contain 32 bytes");
    }
    PerformanceResultGroup group;
    std::copy_n(
        reinterpret_cast<const std::uint8_t*>(mac_key.data()),
        kMacKeyBytes,
        group.mac_key.begin());
    for (const auto& token_handle : tokens) {
      const std::string token = py::cast<py::bytes>(token_handle);
      if (new_modes.find(token) == new_modes.end()) {
        throw std::invalid_argument(
            "Performance result group references an unknown mode token");
      }
      if (!grouped_tokens.insert(token).second) {
        throw std::invalid_argument(
            "Performance mode token belongs to more than one result group");
      }
      group.mode_tokens.push_back(token);
    }
    if (group.mode_tokens.empty()) {
      throw std::invalid_argument("Performance result groups cannot be empty");
    }
    if (!new_groups.emplace(collection_token, std::move(group)).second) {
      throw std::invalid_argument("Duplicate performance collection token");
    }
  }
  if (grouped_tokens.size() != new_modes.size()) {
    throw std::invalid_argument(
        "Every performance mode token must belong to exactly one result group");
  }

  performance_mode_tokens = std::move(new_modes);
  performance_result_groups = std::move(new_groups);
  performance_plan_registered = true;
}

void execute_token_deferred(
    const py::object& model,
    const py::tuple& input_batches,
    const py::bytes& token_value,
    int device_index) {
  if (!performance_plan_registered) {
    throw std::runtime_error("The performance plan was not registered");
  }
  const std::string token = token_value;
  const auto found = performance_mode_tokens.find(token);
  if (found == performance_mode_tokens.end()) {
    throw std::invalid_argument("Unknown or already consumed performance mode token");
  }
  const RegisteredPerformanceInvocation invocation = found->second;
  performance_mode_tokens.erase(found);
  const std::string& mode = invocation.mode;
  if (input_batches.size() != invocation.forward_count) {
    throw std::invalid_argument(
        "Performance input-batch count does not match the registered window");
  }

  c10::InferenceMode inference_guard(true);
  StoredPerformanceResult result;
  result.mode = mode;
  py::object frozen = py::none();
  if (mode == "scored") {
    result.payload.push_back(4);
    append_little_endian(result.payload, invocation.forward_count);
  }

#if VITAKERNELS_WITH_CUDA
  if (device_index < 0) {
    throw std::invalid_argument(
        "CUDA execution requires a non-negative device index");
  }
  check_cuda(cudaSetDevice(device_index), "cudaSetDevice");
  check_cuda(
      cudaDeviceSynchronize(),
      "cudaDeviceSynchronize before forward");
  const c10::cuda::CUDAStream stream =
      c10::cuda::getCurrentCUDAStream(device_index);
  CudaEvent start;
  CudaEvent end;
  check_cuda(
      cudaEventRecord(start.get(), stream.stream()),
      "cudaEventRecord(start)");
  check_cuda(cudaEventSynchronize(start.get()), "cudaEventSynchronize(start)");

  for (std::uint32_t index = 0; index < invocation.forward_count; ++index) {
    const py::tuple inputs = py::cast<py::tuple>(input_batches[index]);
    py::object output = call_model(model, inputs);
    require_active_device(device_index);
    const c10::cuda::CUDAStream active_stream =
        c10::cuda::getCurrentCUDAStream(device_index);
    if (active_stream.stream() != stream.stream()) {
      throw std::runtime_error(
          "Candidate forward returned on a different current CUDA stream");
    }
    validate_output_tree_exact(output);
    if (mode == "scored") {
      encode_output_tree(output, false, result.payload);
    } else if (
        mode == "guard" &&
        static_cast<std::int64_t>(index) == invocation.guard_case_index) {
      frozen = freeze_output(output);
    }
  }
  check_cuda(
      cudaDeviceSynchronize(),
      "cudaDeviceSynchronize after forward");
  check_cuda(
      cudaEventRecord(end.get(), stream.stream()),
      "cudaEventRecord(end)");
  check_cuda(cudaEventSynchronize(end.get()), "cudaEventSynchronize(end)");
  if (mode == "scored") {
    float elapsed_ms = 0.0F;
    check_cuda(
        cudaEventElapsedTime(&elapsed_ms, start.get(), end.get()),
        "cudaEventElapsedTime");
    if (!std::isfinite(elapsed_ms) || elapsed_ms <= 0.0F) {
      throw std::runtime_error("CUDA event timer produced an invalid duration");
    }
    result.elapsed_ms =
        static_cast<double>(elapsed_ms) / invocation.forward_count;
  } else if (mode == "guard") {
    encode_output_tree(frozen, true, result.payload);
  }
#else
  if (device_index != -1) {
    throw std::invalid_argument("CPU execution requires device_index=-1");
  }
  const auto started = std::chrono::steady_clock::now();
  for (std::uint32_t index = 0; index < invocation.forward_count; ++index) {
    const py::tuple inputs = py::cast<py::tuple>(input_batches[index]);
    py::object output = call_model(model, inputs);
    validate_output_tree_exact(output);
    if (mode == "scored") {
      encode_output_tree(output, false, result.payload);
    } else if (
        mode == "guard" &&
        static_cast<std::int64_t>(index) == invocation.guard_case_index) {
      frozen = freeze_output(output);
    }
  }
  const auto ended = std::chrono::steady_clock::now();
  if (mode == "scored") {
    const std::chrono::duration<double, std::milli> duration = ended - started;
    result.elapsed_ms = duration.count() / invocation.forward_count;
    if (!std::isfinite(result.elapsed_ms) || result.elapsed_ms <= 0.0) {
      throw std::runtime_error("Steady-clock timer produced an invalid duration");
    }
  } else if (mode == "guard") {
    encode_output_tree(frozen, true, result.payload);
  }
#endif

  if (!performance_results.emplace(token, std::move(result)).second) {
    throw std::runtime_error("Performance result token was already recorded");
  }
}

py::bytes collect_performance_results(const py::bytes& collection_token_value) {
  if (!performance_plan_registered) {
    throw std::runtime_error("The performance plan was not registered");
  }
  const std::string collection_token = collection_token_value;
  const auto group_iterator = performance_result_groups.find(collection_token);
  if (group_iterator == performance_result_groups.end()) {
    throw std::invalid_argument(
        "Unknown or already consumed performance collection token");
  }
  const PerformanceResultGroup& group = group_iterator->second;
  if (group.mode_tokens.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::overflow_error("Performance result group exceeds packet limits");
  }

  std::vector<std::uint8_t> packet;
  append_raw(packet, kPacketMagic.data(), kPacketMagic.size());
  append_little_endian(packet, kPacketVersion);
  append_little_endian(
      packet,
      static_cast<std::uint32_t>(group.mode_tokens.size()));
  for (const std::string& token : group.mode_tokens) {
    const auto result_iterator = performance_results.find(token);
    if (result_iterator == performance_results.end()) {
      throw std::runtime_error(
          "Performance result group was collected before every invocation completed");
    }
    const StoredPerformanceResult& result = result_iterator->second;
    append_raw(packet, token.data(), token.size());
    const std::uint8_t mode_code =
        result.mode == "warmup" ? 0 : result.mode == "scored" ? 1 : 2;
    packet.push_back(mode_code);
    append_double(packet, result.elapsed_ms);
    append_little_endian(
        packet,
        static_cast<std::uint64_t>(result.payload.size()));
    append_raw(packet, result.payload.data(), result.payload.size());
  }
  append_packet_tag(packet, group.mac_key);

  for (const std::string& token : group.mode_tokens) {
    performance_results.erase(token);
  }
  performance_result_groups.erase(group_iterator);
  return py::bytes(
      reinterpret_cast<const char*>(packet.data()),
      static_cast<py::ssize_t>(packet.size()));
}

std::vector<double> benchmark(
    const py::object& model,
    const py::tuple& inputs,
    int warmups,
    int repetitions,
    int device_index) {
  if (warmups < 0) {
    throw std::invalid_argument("warmups must be non-negative");
  }
  if (repetitions <= 0) {
    throw std::invalid_argument("repetitions must be positive");
  }

  c10::InferenceMode inference_guard(true);

#if VITAKERNELS_WITH_CUDA
  if (device_index < 0) {
    throw std::invalid_argument("CUDA timing requires a non-negative device index");
  }
  check_cuda(cudaSetDevice(device_index), "cudaSetDevice");

  for (int index = 0; index < warmups; ++index) {
    py::object output = call_model(model, inputs);
  }
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize after warm-up");

  const c10::cuda::CUDAStream stream =
      c10::cuda::getCurrentCUDAStream(device_index);
  CudaEvent start;
  CudaEvent end;
  std::vector<double> measurements;
  measurements.reserve(static_cast<std::size_t>(repetitions));

  for (int index = 0; index < repetitions; ++index) {
    check_cuda(
        cudaEventRecord(start.get(), stream.stream()),
        "cudaEventRecord(start)");
    py::object output = call_model(model, inputs);
    require_active_device(device_index);
    const c10::cuda::CUDAStream active_stream =
        c10::cuda::getCurrentCUDAStream(device_index);
    if (active_stream.stream() != stream.stream()) {
      throw std::runtime_error(
          "Candidate forward returned on a different current CUDA stream");
    }
    check_cuda(
        cudaEventRecord(end.get(), stream.stream()),
        "cudaEventRecord(end)");
    check_cuda(cudaEventSynchronize(end.get()), "cudaEventSynchronize(end)");
    float elapsed_ms = 0.0F;
    check_cuda(
        cudaEventElapsedTime(&elapsed_ms, start.get(), end.get()),
        "cudaEventElapsedTime");
    if (!std::isfinite(elapsed_ms) || elapsed_ms < 0.0F) {
      throw std::runtime_error("CUDA event timer produced an invalid duration");
    }
    measurements.push_back(static_cast<double>(elapsed_ms));
  }
  return measurements;
#else
  if (device_index != -1) {
    throw std::invalid_argument("CPU timing requires device_index=-1");
  }
  for (int index = 0; index < warmups; ++index) {
    py::object output = call_model(model, inputs);
  }

  std::vector<double> measurements;
  measurements.reserve(static_cast<std::size_t>(repetitions));
  for (int index = 0; index < repetitions; ++index) {
    const auto started = std::chrono::steady_clock::now();
    py::object output = call_model(model, inputs);
    const auto ended = std::chrono::steady_clock::now();
    const std::chrono::duration<double, std::milli> elapsed = ended - started;
    measurements.push_back(elapsed.count());
  }
  return measurements;
#endif
}

void synchronize(int device_index) {
#if VITAKERNELS_WITH_CUDA
  if (device_index < 0) {
    throw std::invalid_argument(
        "CUDA synchronization requires a non-negative device index");
  }
  check_cuda(cudaSetDevice(device_index), "cudaSetDevice");
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
#else
  if (device_index != -1) {
    throw std::invalid_argument("CPU synchronization requires device_index=-1");
  }
#endif
}

py::object snapshot_output(const py::object& output, int device_index) {
  c10::InferenceMode inference_guard(true);
  // Correctness keeps full-device synchronization; timing guards remain distinct.
  synchronize(device_index);
  py::object frozen = freeze_output(output);
  synchronize(device_index);
  return frozen;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "execute",
      &execute_mode,
      py::arg("model"),
      py::arg("inputs"),
      py::arg("mode"),
      py::arg("device_index"));
  module.def(
      "execute_window",
      &execute_window_mode,
      py::arg("model"),
      py::arg("input_batches"),
      py::arg("mode"),
      py::arg("guard_case_index"),
      py::arg("device_index"));
  module.def(
      "register_performance_plan",
      &register_performance_plan,
      py::arg("mode_entries"),
      py::arg("group_entries"));
  module.def(
      "execute_token_deferred",
      &execute_token_deferred,
      py::arg("model"),
      py::arg("inputs"),
      py::arg("token"),
      py::arg("device_index"));
  module.def(
      "collect_performance_results",
      &collect_performance_results,
      py::arg("collection_token"));
  module.def(
      "benchmark",
      &benchmark,
      py::arg("model"),
      py::arg("inputs"),
      py::arg("warmups"),
      py::arg("repetitions"),
      py::arg("device_index"));
  module.def("synchronize", &synchronize, py::arg("device_index"));
  module.def(
      "snapshot_output", &snapshot_output, py::arg("output"), py::arg("device_index"));
  module.attr("uses_cuda") = py::bool_(VITAKERNELS_WITH_CUDA != 0);
}
