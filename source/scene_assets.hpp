#pragma once

#include "graphics_internal.hpp"

#include <cstddef>
#include <filesystem>
#include <span>

namespace graphics::internal {

struct SceneAssets {
	VkBuffer vertex_buffer{};
	VmaAllocation vertex_allocation{};
	VkBuffer index_buffer{};
	VmaAllocation index_allocation{};
	VkImage albedo_image{};
	VmaAllocation albedo_allocation{};
	VkImageView albedo_view{};
	VkSampler albedo_sampler{};
	uint32_t mip_levels{};
};

bool uploadSceneAssets(SceneAssets& assets, std::span<const std::byte> vertices,
                       std::span<const std::byte> indices, const std::filesystem::path& texture_path);
void destroySceneAssets(SceneAssets& assets);

} // namespace graphics::internal
