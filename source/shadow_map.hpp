#pragma once

#include "graphics_internal.hpp"

namespace graphics::internal {

struct ShadowMap {
	VkFormat format{};
	VkImage image{};
	VmaAllocation allocation{};
	VkImageView view{};
	VkSampler sampler{};
	bool readable{};
};

inline constexpr VkImageLayout shadow_read_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

bool createShadowMap(ShadowMap& map);
void destroyShadowMap(ShadowMap& map);
void beginShadowPass(VkCommandBuffer command_buffer, const ShadowMap& map, float depth_bias);
void endShadowPass(VkCommandBuffer command_buffer, ShadowMap& map);

} // namespace graphics::internal
