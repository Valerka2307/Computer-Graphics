#include "scene_assets.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <vector>

#define STBI_ONLY_PNG
#define STBI_NO_STDIO
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace graphics::internal {
namespace {

constexpr VkFormat albedo_format = VK_FORMAT_R8G8B8A8_SRGB;
constexpr size_t channels = 4;

struct TextureData {
	std::vector<uint8_t> pixels;
	std::vector<VkBufferImageCopy> regions;
};

VkBufferImageCopy mipRegion(uint32_t level, uint32_t width, uint32_t height, VkDeviceSize offset) {
	return {
		.bufferOffset = offset,
		.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1},
		.imageExtent = {width, height, 1},
	};
}

void generateMipmaps(TextureData& texture, uint32_t width, uint32_t height) {
	std::array<float, 256> srgb_to_linear;
	for (size_t i = 0; i < srgb_to_linear.size(); ++i) {
		const float value = static_cast<float>(i) / 255.0f;
		srgb_to_linear[i] = value <= 0.04045f ? value / 12.92f : std::pow((value + 0.055f) / 1.055f, 2.4f);
	}
	size_t source_offset = 0;
	while (width > 1 || height > 1) {
		const uint32_t next_width = std::max(1u, width / 2);
		const uint32_t next_height = std::max(1u, height / 2);
		const size_t output_offset = texture.pixels.size();
		texture.regions.push_back(mipRegion(static_cast<uint32_t>(texture.regions.size()),
		                                    next_width, next_height, output_offset));
		texture.pixels.resize(output_offset + size_t(next_width) * next_height * channels);

		for (uint32_t y = 0; y < next_height; ++y) {
			const size_t top = size_t(y) * height / next_height;
			const size_t bottom = size_t(y + 1) * height / next_height;
			for (uint32_t x = 0; x < next_width; ++x) {
				const size_t left = size_t(x) * width / next_width;
				const size_t right = size_t(x + 1) * width / next_width;
				float sum[channels] = {};
				for (size_t sy = top; sy < bottom; ++sy) {
					for (size_t sx = left; sx < right; ++sx) {
						const uint8_t* pixel = texture.pixels.data() + source_offset + (sy * width + sx) * channels;
						for (size_t channel = 0; channel < 3; ++channel) {
							sum[channel] += srgb_to_linear[pixel[channel]];
						}
						sum[3] += pixel[3];
					}
				}
				const float samples = static_cast<float>((bottom - top) * (right - left));
				uint8_t* output = texture.pixels.data() + output_offset + (size_t(y) * next_width + x) * channels;
				for (size_t channel = 0; channel < 3; ++channel) {
					const float linear = sum[channel] / samples;
					const float srgb = linear <= 0.0031308f ? 12.92f * linear : 1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f;
					output[channel] = static_cast<uint8_t>(std::lround(srgb * 255.0f));
				}
				output[3] = static_cast<uint8_t>(std::lround(sum[3] / samples));
			}
		}
		width = next_width;
		height = next_height;
		source_offset = output_offset;
	}
}

TextureData loadTexture(const std::filesystem::path& path) {
	std::ifstream input(path, std::ios::binary | std::ios::ate);
	const std::streamoff size = input.tellg();
	if (size <= 0 || size > std::numeric_limits<int>::max()) {
		std::cerr << "Cannot read texture " << path << '\n';
		return {};
	}
	std::vector<stbi_uc> file(static_cast<size_t>(size));
	input.seekg(0);
	if (!input.read(reinterpret_cast<char*>(file.data()), size)) {
		std::cerr << "Cannot read texture " << path << '\n';
		return {};
	}

	int decoded_width = 0;
	int decoded_height = 0;
	const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> decoded(
		stbi_load_from_memory(file.data(), static_cast<int>(file.size()), &decoded_width, &decoded_height,
		                      nullptr, STBI_rgb_alpha),
		stbi_image_free);
	if (!decoded) {
		std::cerr << "Cannot decode PNG " << path << '\n';
		return {};
	}

	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const auto width = static_cast<uint32_t>(decoded_width);
	const auto height = static_cast<uint32_t>(decoded_height);
	if (std::max(width, height) > properties.limits.maxImageDimension2D) {
		std::cerr << "Texture exceeds the device's maximum image size\n";
		return {};
	}

	TextureData texture;
	texture.pixels.assign(decoded.get(), decoded.get() + size_t(width) * height * channels);
	texture.regions.push_back(mipRegion(0, width, height, 0));
	generateMipmaps(texture, width, height);
	return texture;
}

constexpr VmaAllocationCreateInfo device_allocation = {
	.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
};

bool createGeometryBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer, VmaAllocation& allocation) {
	const VkBufferCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	};
	return vmaCreateBuffer(context.allocator, &info, &device_allocation, &buffer, &allocation, nullptr) == VK_SUCCESS;
}

bool createAlbedoImage(SceneAssets& assets, VkExtent3D extent) {
	const VkImageCreateInfo image = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = albedo_format,
		.extent = extent,
		.mipLevels = assets.mip_levels,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
	};
	if (vmaCreateImage(context.allocator, &image, &device_allocation, &assets.albedo_image,
	                   &assets.albedo_allocation, nullptr) != VK_SUCCESS) {
		return false;
	}

	const VkImageViewCreateInfo view = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = assets.albedo_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = albedo_format,
		.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = assets.mip_levels, .layerCount = 1},
	};
	if (vkCreateImageView(context.device, &view, nullptr, &assets.albedo_view) != VK_SUCCESS) {
		return false;
	}

	const VkSamplerCreateInfo sampler = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.maxLod = static_cast<float>(assets.mip_levels - 1),
	};
	return vkCreateSampler(context.device, &sampler, nullptr, &assets.albedo_sampler) == VK_SUCCESS;
}

struct UploadBatch {
	VkBuffer buffer{};
	VmaAllocation allocation{};
	VkCommandPool pool{};

	~UploadBatch() {
		vkDestroyCommandPool(context.device, pool, nullptr);
		vmaDestroyBuffer(context.allocator, buffer, allocation);
	}
};

VkDeviceSize alignToTexel(VkDeviceSize offset) {
	return ((offset + channels - 1) / channels) * channels;
}

VkBufferMemoryBarrier geometryBarrier(VkBuffer buffer, VkAccessFlags read_access) {
	return {
		.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = read_access,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.buffer = buffer,
		.size = VK_WHOLE_SIZE,
	};
}

} // namespace

bool uploadSceneAssets(SceneAssets& assets, std::span<const std::byte> vertices,
                       std::span<const std::byte> indices, const std::filesystem::path& texture_path) {
	TextureData texture = loadTexture(texture_path);
	if (texture.regions.empty()) {
		return false;
	}
	assets.mip_levels = static_cast<uint32_t>(texture.regions.size());
	if (!createGeometryBuffer(vertices.size(), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, assets.vertex_buffer, assets.vertex_allocation)
	    || !createGeometryBuffer(indices.size(), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, assets.index_buffer, assets.index_allocation)
	    || !createAlbedoImage(assets, texture.regions.front().imageExtent)) {
		std::cerr << "Cannot allocate device-local mesh or texture resources\n";
		return false;
	}

	const VkDeviceSize indices_offset = alignToTexel(vertices.size());
	const VkDeviceSize pixels_offset = alignToTexel(indices_offset + indices.size());
	const VkBufferCreateInfo staging = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = pixels_offset + texture.pixels.size(),
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	};
	const VmaAllocationCreateInfo staging_memory = {
		.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};
	UploadBatch upload;
	VmaAllocationInfo mapping{};
	if (vmaCreateBuffer(context.allocator, &staging, &staging_memory, &upload.buffer, &upload.allocation, &mapping) != VK_SUCCESS) {
		return false;
	}
	auto* staging_bytes = static_cast<std::byte*>(mapping.pMappedData);
	std::memcpy(staging_bytes, vertices.data(), vertices.size());
	std::memcpy(staging_bytes + indices_offset, indices.data(), indices.size());
	std::memcpy(staging_bytes + pixels_offset, texture.pixels.data(), texture.pixels.size());
	if (vmaFlushAllocation(context.allocator, upload.allocation, 0, staging.size) != VK_SUCCESS) {
		return false;
	}
	for (auto& region : texture.regions) {
		region.bufferOffset += pixels_offset;
	}

	const VkCommandPoolCreateInfo pool = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	if (vkCreateCommandPool(context.device, &pool, nullptr, &upload.pool) != VK_SUCCESS) {
		return false;
	}
	const VkCommandBufferAllocateInfo command = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = upload.pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	VkCommandBuffer cmd;
	if (vkAllocateCommandBuffers(context.device, &command, &cmd) != VK_SUCCESS) {
		return false;
	}

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	if (vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS) {
		return false;
	}
	VkImageMemoryBarrier image = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = assets.albedo_image,
		.subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = assets.mip_levels, .layerCount = 1},
	};
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &image);

	const VkBufferCopy vertex_copy = {.size = vertices.size()};
	const VkBufferCopy index_copy = {.srcOffset = indices_offset, .size = indices.size()};
	vkCmdCopyBuffer(cmd, upload.buffer, assets.vertex_buffer, 1, &vertex_copy);
	vkCmdCopyBuffer(cmd, upload.buffer, assets.index_buffer, 1, &index_copy);
	vkCmdCopyBufferToImage(cmd, upload.buffer, assets.albedo_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
	                       assets.mip_levels, texture.regions.data());

	const VkBufferMemoryBarrier geometry[] = {
		geometryBarrier(assets.vertex_buffer, VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT),
		geometryBarrier(assets.index_buffer, VK_ACCESS_INDEX_READ_BIT),
	};
	image.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	image.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
	image.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
	image.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
	                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 2, geometry, 1, &image);
	if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
		return false;
	}
	const VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
	return vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS
		&& vkQueueWaitIdle(context.graphics_queue) == VK_SUCCESS;
}

void destroySceneAssets(SceneAssets& assets) {
	vkDestroySampler(context.device, assets.albedo_sampler, nullptr);
	vkDestroyImageView(context.device, assets.albedo_view, nullptr);
	vmaDestroyImage(context.allocator, assets.albedo_image, assets.albedo_allocation);
	vmaDestroyBuffer(context.allocator, assets.vertex_buffer, assets.vertex_allocation);
	vmaDestroyBuffer(context.allocator, assets.index_buffer, assets.index_allocation);
	assets = {};
}

} // namespace graphics::internal
