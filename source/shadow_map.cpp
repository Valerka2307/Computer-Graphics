#include "shadow_map.hpp"

#include <iostream>

namespace graphics::internal {
namespace {

constexpr uint32_t shadow_size = 2048;
constexpr VkImageLayout attachment_layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
constexpr VkImageSubresourceRange depth_range = {
	.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
	.levelCount = 1,
	.layerCount = 1,
};
constexpr VkPipelineStageFlags depth_stages = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;

VkFormat shadowFormat() {
	constexpr VkFormatFeatureFlags2 required = VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
		VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT | VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT;
	for (const auto format : {VK_FORMAT_D32_SFLOAT, VK_FORMAT_D16_UNORM}) {
		VkFormatProperties3 format_features = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
		VkFormatProperties2 properties = {
			.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
			.pNext = &format_features,
		};
		vkGetPhysicalDeviceFormatProperties2(context.physical_device, format, &properties);
		if ((format_features.optimalTilingFeatures & required) == required) {
			return format;
		}
	}
	return VK_FORMAT_UNDEFINED;
}

} // namespace

bool createShadowMap(ShadowMap& map) {
	map.format = shadowFormat();
	if (map.format == VK_FORMAT_UNDEFINED) {
		std::cerr << "No sampled depth format supports shadow comparisons\n";
		return false;
	}

	const VkImageCreateInfo image = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = map.format,
		.extent = {shadow_size, shadow_size, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
	};
	const VmaAllocationCreateInfo allocation = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
	if (vmaCreateImage(context.allocator, &image, &allocation, &map.image, &map.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate the shadow map\n";
		return false;
	}

	const VkImageViewCreateInfo view = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = map.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = map.format,
		.subresourceRange = depth_range,
	};
	if (vkCreateImageView(context.device, &view, nullptr, &map.view) != VK_SUCCESS) {
		std::cerr << "Failed to create the shadow map image view\n";
		return false;
	}

	const VkSamplerCreateInfo sampler = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	if (vkCreateSampler(context.device, &sampler, nullptr, &map.sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create the shadow comparison sampler\n";
		return false;
	}
	return true;
}

void destroyShadowMap(ShadowMap& map) {
	vkDestroySampler(context.device, map.sampler, nullptr);
	vkDestroyImageView(context.device, map.view, nullptr);
	vmaDestroyImage(context.allocator, map.image, map.allocation);
	map = {};
}

void beginShadowPass(VkCommandBuffer command_buffer, const ShadowMap& map, float depth_bias) {
	const VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = map.readable ? VkAccessFlags{VK_ACCESS_SHADER_READ_BIT} : VkAccessFlags{0},
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = map.readable ? shadow_read_layout : VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = attachment_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = map.image,
		.subresourceRange = depth_range,
	};
	vkCmdPipelineBarrier(command_buffer,
	                     map.readable ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     depth_stages, 0, 0, nullptr, 0, nullptr, 1, &barrier);

	const VkRenderingAttachmentInfo depth = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = map.view,
		.imageLayout = attachment_layout,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = {.depthStencil = {1.0f, 0}},
	};
	const VkRenderingInfo rendering = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = {.extent = {shadow_size, shadow_size}},
		.layerCount = 1,
		.pDepthAttachment = &depth,
	};
	vkCmdBeginRendering(command_buffer, &rendering);

	const VkViewport viewport = {.width = shadow_size, .height = shadow_size, .maxDepth = 1.0f};
	vkCmdSetViewport(command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(command_buffer, 0, 1, &rendering.renderArea);
	vkCmdSetDepthBias(command_buffer, 1.25f, 0.0f, depth_bias);
}

void endShadowPass(VkCommandBuffer command_buffer, ShadowMap& map) {
	vkCmdEndRendering(command_buffer);
	const VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = attachment_layout,
		.newLayout = shadow_read_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = map.image,
		.subresourceRange = depth_range,
	};
	vkCmdPipelineBarrier(command_buffer, depth_stages, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &barrier);
	map.readable = true;
}

} // namespace graphics::internal
