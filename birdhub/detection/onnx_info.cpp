#include "onnx_info.hpp"

#include <cstdint>
#include <fstream>
#include <iterator>
#include <vector>

namespace {

// Minimal protobuf reader over a byte range: enough to walk nested messages
// and read varints; everything else is skipped by its wire type.
class ProtoReader {
public:
    ProtoReader(const uint8_t* begin, const uint8_t* end) : pos_(begin), end_(end) {}

    bool done() const { return pos_ >= end_; }

    // Reads the next field header; false on malformed input.
    bool next(uint32_t& field, uint32_t& wire_type) {
        uint64_t key;
        if (!varint(key)) {
            return false;
        }
        field = static_cast<uint32_t>(key >> 3);
        wire_type = static_cast<uint32_t>(key & 7);
        return field != 0;
    }

    bool varint(uint64_t& value) {
        value = 0;
        for (int shift = 0; shift < 64 && pos_ < end_; shift += 7) {
            const uint8_t byte = *pos_++;
            value |= static_cast<uint64_t>(byte & 0x7F) << shift;
            if ((byte & 0x80) == 0) {
                return true;
            }
        }
        return false;
    }

    // A length-delimited field (wire type 2) as its own reader.
    bool message(ProtoReader& sub) {
        uint64_t length;
        if (!varint(length) || length > static_cast<uint64_t>(end_ - pos_)) {
            return false;
        }
        sub = ProtoReader(pos_, pos_ + length);
        pos_ += length;
        return true;
    }

    bool skip(uint32_t wire_type) {
        uint64_t ignored;
        ProtoReader sub(nullptr, nullptr);
        switch (wire_type) {
        case 0: return varint(ignored);
        case 1: return advance(8);
        case 2: return message(sub);
        case 5: return advance(4);
        default: return false; // groups (3, 4) are not used by ONNX
        }
    }

private:
    bool advance(size_t n) {
        if (n > static_cast<size_t>(end_ - pos_)) {
            return false;
        }
        pos_ += n;
        return true;
    }

    const uint8_t* pos_;
    const uint8_t* end_;
};

// Finds the first field `wanted` of wire type 2 in `in` and returns it in `out`.
bool find_message(ProtoReader in, uint32_t wanted, ProtoReader& out) {
    uint32_t field, wire_type;
    while (!in.done() && in.next(field, wire_type)) {
        if (field == wanted && wire_type == 2) {
            return in.message(out);
        }
        if (!in.skip(wire_type)) {
            return false;
        }
    }
    return false;
}

// Dimensions of a TensorShapeProto; -1 for a symbolic (dynamic) dimension.
std::vector<int64_t> read_dims(ProtoReader shape) {
    std::vector<int64_t> dims;
    uint32_t field, wire_type;
    while (!shape.done() && shape.next(field, wire_type)) {
        ProtoReader dim(nullptr, nullptr);
        if (field != 1 || wire_type != 2 || !shape.message(dim)) { // dim
            if (!shape.skip(wire_type)) {
                return {};
            }
            continue;
        }
        int64_t value = -1;
        uint32_t dim_field, dim_wire;
        while (!dim.done() && dim.next(dim_field, dim_wire)) {
            uint64_t v;
            if (dim_field == 1 && dim_wire == 0 && dim.varint(v)) { // dim_value
                value = static_cast<int64_t>(v);
            } else if (!dim.skip(dim_wire)) {
                return {};
            }
        }
        dims.push_back(value);
    }
    return dims;
}

}

std::optional<cv::Size> onnx_input_size(const std::string& model_path) {
    std::ifstream file(model_path, std::ios::binary);
    if (!file) {
        return std::nullopt;
    }
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    ProtoReader model(bytes.data(), bytes.data() + bytes.size());

    // ModelProto.graph (7) -> GraphProto.input (11) -> ValueInfoProto.type (2)
    // -> TypeProto.tensor_type (1) -> Tensor.shape (2)
    ProtoReader graph(nullptr, nullptr), input(nullptr, nullptr), type(nullptr, nullptr),
        tensor(nullptr, nullptr), shape(nullptr, nullptr);
    if (!find_message(model, 7, graph) || !find_message(graph, 11, input) ||
        !find_message(input, 2, type) || !find_message(type, 1, tensor) ||
        !find_message(tensor, 2, shape)) {
        return std::nullopt;
    }
    const std::vector<int64_t> dims = read_dims(shape);
    if (dims.size() != 4 || dims[2] <= 0 || dims[3] <= 0) {
        return std::nullopt;
    }
    return cv::Size(static_cast<int>(dims[3]), static_cast<int>(dims[2]));
}
