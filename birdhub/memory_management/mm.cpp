#include "mm.hpp"

ImageStore::ImageStore(int size)
{
    // check if size is negative
    if (size <= 0)
    {
        throw std::invalid_argument("Size must be greater than 0.");
    }
    // check if size is too large
    if (size > MAX_IMAGE_STORE_SIZE)
    {
        throw std::invalid_argument("Size must be less than " + std::to_string(MAX_IMAGE_STORE_SIZE) + ".");
    }
    this->size = size;
}

void ImageStore::put(Timestamp timestamp, cv::Mat &image)
{
    // check if image is empty
    if (image.empty())
    {
        throw std::invalid_argument("Image must not be empty.");
    }
    std::lock_guard<std::mutex> lock(this->mutex);
    // two frames in the same millisecond: keep the newer one, and don't
    // queue the key twice (that would evict it early)
    auto existing = this->image_map.find(timestamp);
    if (existing != this->image_map.end())
    {
        existing->second = image;
        return;
    }
    // check if store is full
    if (this->timestamp_queue.size() >= this->size)
    {
        // get front element from queue and delete it from map
        Timestamp front = this->timestamp_queue.front();
        this->image_map.erase(front);
        // delete front element from queue
        this->timestamp_queue.pop_front();
    }
    this->timestamp_queue.push_back(timestamp);
    this->image_map[timestamp] = image;
}

std::optional<cv::Mat> ImageStore::get(Timestamp timestamp)
{
    std::lock_guard<std::mutex> lock(this->mutex);
    auto it = this->image_map.find(timestamp);
    if (it == this->image_map.end())
    {
        return std::nullopt;
    }
    return it->second;
}
