/*
    Reads the input size of an ONNX model without loading it.

    OpenCV's dnn module does not expose the input shape an ONNX file
    declares, so the few protobuf fields on the path
    ModelProto.graph.input[0].type.tensor_type.shape are read directly.
*/

#pragma once

#include <optional>
#include <string>
#include <opencv2/core.hpp>

// Width and height of the model's first input if it is a fixed-size image
// tensor (N x C x H x W). Returns nullopt if the file cannot be read or the
// size is dynamic (e.g. exported with --dynamic).
std::optional<cv::Size> onnx_input_size(const std::string& model_path);
