#include "graphics_internal.hpp"

#include <iostream>
#include <vector>

#include <vulkan/vulkan.h>

#include <GLFW/glfw3.h>

#include <VkBootstrap.h>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable: 4100 4189 4324)
#endif // _MSC_VER
#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>
#ifdef _MSC_VER
#pragma warning(pop)
#endif // _MSC_VER

#include <backends/imgui_impl_vulkan.h>

namespace graphics::internal {

namespace {

VkInstance vk_instance;
uint32_t vk_api_version;
VkSurfaceKHR vk_surface;

VkSwapchainKHR vk_swapchain;
VkColorSpaceKHR vk_swapchain_color_space;
std::vector<VkImageView> vk_swapchain_image_views;
uint32_t vk_swapchain_current_image;

uint32_t vk_swapchain_resize_width;
uint32_t vk_swapchain_resize_height;
bool vk_swapchain_resize_require;

constexpr VkFormat depth_format = VK_FORMAT_D16_UNORM;

struct Attachment {
	VkImage image;
	VmaAllocation allocation;
	VkImageView view;
};

Attachment depth_attachment;
Attachment msaa_color_attachment;

std::vector<VkFramebuffer> vk_framebuffers;

VkSemaphore vk_semaphore_image_available;
std::vector<VkSemaphore> vk_semaphores_image_finished;
VkFence vk_fence_frame_in_flight;

VkCommandPool vk_command_pool;
VkCommandBuffer vk_command_buffer;

VkDescriptorPool vk_imgui_descriptor_pool;
VkRenderPass vk_imgui_render_pass;
std::vector<VkFramebuffer> vk_imgui_framebuffers;
VkCommandPool vk_imgui_command_pool;
VkCommandBuffer vk_imgui_command_buffer;
bool imgui_initialized;

VkSampleCountFlags formatSampleCounts(VkFormat format, VkImageUsageFlags usage) {
	VkImageFormatProperties properties = {};
	if (vkGetPhysicalDeviceImageFormatProperties(context.physical_device, format, VK_IMAGE_TYPE_2D,
	                                            VK_IMAGE_TILING_OPTIMAL, usage, 0, &properties) != VK_SUCCESS) {
		return 0;
	}
	return properties.sampleCounts;
}

VkSampleCountFlagBits chooseSceneSamples() {
	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const VkSampleCountFlags supported = properties.limits.framebufferColorSampleCounts
		& properties.limits.framebufferDepthSampleCounts
		& formatSampleCounts(context.swapchain_format, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
		& formatSampleCounts(depth_format, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);

	for (const auto samples : {VK_SAMPLE_COUNT_4_BIT, VK_SAMPLE_COUNT_2_BIT}) {
		if (supported & samples) {
			return samples;
		}
	}
	return VK_SAMPLE_COUNT_1_BIT;
}

bool createAttachment(Attachment& attachment, VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect) {
	const VkImageCreateInfo image = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = {context.swapchain_extent.width, context.swapchain_extent.height, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = context.scene_samples,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo allocation = {.usage = VMA_MEMORY_USAGE_AUTO};
	if (vmaCreateImage(context.allocator, &image, &allocation, &attachment.image, &attachment.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate scene attachment\n";
		return false;
	}
	const VkImageViewCreateInfo view = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = attachment.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = {.aspectMask = aspect, .levelCount = 1, .layerCount = 1},
	};
	if (vkCreateImageView(context.device, &view, nullptr, &attachment.view) != VK_SUCCESS) {
		std::cerr << "Failed to create scene attachment view\n";
		return false;
	}
	return true;
}

void destroyAttachment(Attachment& attachment) {
	vkDestroyImageView(context.device, attachment.view, nullptr);
	vmaDestroyImage(context.allocator, attachment.image, attachment.allocation);
	attachment = {};
}

bool createSceneRenderPass() {
	const bool multisampled = context.scene_samples != VK_SAMPLE_COUNT_1_BIT;
	const VkAttachmentDescription attachments[] = {
		{
			.format = context.swapchain_format,
			.samples = context.scene_samples,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = multisampled ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		},
		{
			.format = depth_format,
			.samples = context.scene_samples,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		},
		{
			.format = context.swapchain_format,
			.samples = VK_SAMPLE_COUNT_1_BIT,
			.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
			.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
			.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
			.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		},
	};
	const VkAttachmentReference color = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
	const VkAttachmentReference depth = {1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
	const VkAttachmentReference resolve = {2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
	const VkSubpassDescription subpass = {
		.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
		.colorAttachmentCount = 1,
		.pColorAttachments = &color,
		.pResolveAttachments = multisampled ? &resolve : nullptr,
		.pDepthStencilAttachment = &depth,
	};
	const VkSubpassDependency acquire = {
		.srcSubpass = VK_SUBPASS_EXTERNAL,
		.dstSubpass = 0,
		.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
		                VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
		.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
		                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
	};
	const VkRenderPassCreateInfo render_pass = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
		.attachmentCount = multisampled ? 3u : 2u,
		.pAttachments = attachments,
		.subpassCount = 1,
		.pSubpasses = &subpass,
		.dependencyCount = 1,
		.pDependencies = &acquire,
	};
	if (vkCreateRenderPass(context.device, &render_pass, nullptr, &context.render_pass) != VK_SUCCESS) {
		std::cerr << "Failed to create scene render pass\n";
		return false;
	}
	return true;
}

bool createSceneFramebuffers() {
	const bool multisampled = context.scene_samples != VK_SAMPLE_COUNT_1_BIT;
	// prepare() waits on the frame fence, so the attachments can be shared between swapchain images.
	if (!createAttachment(depth_attachment, depth_format, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT)
	    || (multisampled && !createAttachment(msaa_color_attachment, context.swapchain_format,
	                                          VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_IMAGE_ASPECT_COLOR_BIT))) {
		return false;
	}

	vk_framebuffers.resize(vk_swapchain_image_views.size());
	for (size_t i = 0; i < vk_framebuffers.size(); ++i) {
		const VkImageView swapchain_view = vk_swapchain_image_views[i];
		const VkImageView views[] = {
			multisampled ? msaa_color_attachment.view : swapchain_view,
			depth_attachment.view,
			swapchain_view,
		};
		const VkFramebufferCreateInfo info = {
			.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
			.renderPass = context.render_pass,
			.attachmentCount = multisampled ? 3u : 2u,
			.pAttachments = views,
			.width = context.swapchain_extent.width,
			.height = context.swapchain_extent.height,
			.layers = 1,
		};
		if (vkCreateFramebuffer(context.device, &info, nullptr, &vk_framebuffers[i]) != VK_SUCCESS) {
			std::cerr << "Failed to create scene framebuffer #" << i << '\n';
			return false;
		}
	}
	return true;
}

bool createImGuiFramebuffers() {
	vk_imgui_framebuffers.resize(vk_swapchain_image_views.size());
	for (size_t i = 0; i < vk_imgui_framebuffers.size(); ++i) {
		const VkFramebufferCreateInfo info = {
			.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
			.renderPass = vk_imgui_render_pass,
			.attachmentCount = 1,
			.pAttachments = &vk_swapchain_image_views[i],
			.width = context.swapchain_extent.width,
			.height = context.swapchain_extent.height,
			.layers = 1,
		};
		if (vkCreateFramebuffer(context.device, &info, nullptr, &vk_imgui_framebuffers[i]) != VK_SUCCESS) {
			std::cerr << "Failed to create ImGui framebuffer #" << i << '\n';
			return false;
		}
	}
	return true;
}

bool createPresentSemaphores() {
	const VkSemaphoreCreateInfo info = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
	vk_semaphores_image_finished.resize(vk_swapchain_image_views.size());
	for (auto& semaphore : vk_semaphores_image_finished) {
		if (vkCreateSemaphore(context.device, &info, nullptr, &semaphore) != VK_SUCCESS) {
			std::cerr << "Failed to create presentation semaphore\n";
			return false;
		}
	}
	return true;
}

void destroySwapchainTargets() {
	for (const auto framebuffer : vk_imgui_framebuffers) {
		vkDestroyFramebuffer(context.device, framebuffer, nullptr);
	}
	vk_imgui_framebuffers.clear();
	for (const auto framebuffer : vk_framebuffers) {
		vkDestroyFramebuffer(context.device, framebuffer, nullptr);
	}
	vk_framebuffers.clear();
	for (const auto semaphore : vk_semaphores_image_finished) {
		vkDestroySemaphore(context.device, semaphore, nullptr);
	}
	vk_semaphores_image_finished.clear();
	for (const auto view : vk_swapchain_image_views) {
		vkDestroyImageView(context.device, view, nullptr);
	}
	vk_swapchain_image_views.clear();
	if (context.allocator != VK_NULL_HANDLE) {
		destroyAttachment(msaa_color_attachment);
		destroyAttachment(depth_attachment);
	}
}

bool useSwapchain(vkb::Swapchain& swapchain) {
	vk_swapchain = swapchain.swapchain;
	vk_swapchain_color_space = swapchain.color_space;
	context.swapchain_format = swapchain.image_format;
	context.swapchain_extent = swapchain.extent;
	auto views = swapchain.get_image_views();
	if (!views) {
		std::cerr << views.error().message() << '\n';
		return false;
	}
	vk_swapchain_image_views = std::move(views.value());
	return true;
}

bool initializeImGUI() {
	const VkDescriptorPoolSize descriptor_pool_sizes[] = {
		{
			.type = VK_DESCRIPTOR_TYPE_SAMPLER,
			.descriptorCount = IMGUI_IMPL_VULKAN_MINIMUM_SAMPLER_POOL_SIZE,
		},
		{
			.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
			.descriptorCount = IMGUI_IMPL_VULKAN_MINIMUM_SAMPLED_IMAGE_POOL_SIZE,
		},
	};

	const VkDescriptorPoolCreateInfo descriptor_pool = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
		.maxSets = IMGUI_IMPL_VULKAN_MINIMUM_SAMPLER_POOL_SIZE + IMGUI_IMPL_VULKAN_MINIMUM_SAMPLED_IMAGE_POOL_SIZE,
		.poolSizeCount = sizeof(descriptor_pool_sizes) / sizeof(descriptor_pool_sizes[0]),
		.pPoolSizes = descriptor_pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &descriptor_pool, nullptr,
							   &vk_imgui_descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor pool for ImGUI rendering\n";
		return false;
	}

	const VkAttachmentDescription render_pass_attachment = {
		.format = context.swapchain_format,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
		.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
		.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
	};

	const VkAttachmentReference render_pass_attachment_ref = {
		.attachment = 0,
		.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
	};

	const VkSubpassDescription render_pass_subpass = {
		.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
		.colorAttachmentCount = 1,
		.pColorAttachments = &render_pass_attachment_ref,
	};

	const VkSubpassDependency render_pass_dependency = {
		.srcSubpass = VK_SUBPASS_EXTERNAL,
		.dstSubpass = 0,
		.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
		.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
						 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
		.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
	};

	const VkRenderPassCreateInfo render_pass = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &render_pass_attachment,
		.subpassCount = 1,
		.pSubpasses = &render_pass_subpass,
		.dependencyCount = 1,
		.pDependencies = &render_pass_dependency,
	};

	if (vkCreateRenderPass(context.device, &render_pass, nullptr,
						   &vk_imgui_render_pass) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan render pass for ImGUI rendering\n";
		return false;
	}

	if (!createImGuiFramebuffers()) {
		return false;
	}
	const auto swapchain_images_count = static_cast<uint32_t>(vk_swapchain_image_views.size());

	const VkCommandPoolCreateInfo command_pool = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};

	if (vkCreateCommandPool(context.device, &command_pool, nullptr,
							&vk_imgui_command_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan command pool for ImGUI rendering\n";
		return false;
	}

	const VkCommandBufferAllocateInfo command_buffer = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = vk_imgui_command_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};

	if (vkAllocateCommandBuffers(context.device, &command_buffer,
								 &vk_imgui_command_buffer) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan command buffer for ImGUI rendering\n";
		return false;
	}

	ImGui_ImplVulkan_InitInfo init = {
		.ApiVersion = vk_api_version,
		.Instance = vk_instance,
		.PhysicalDevice = context.physical_device,
		.Device = context.device,
		.QueueFamily = context.graphics_queue_index,
		.Queue = context.graphics_queue,
		.DescriptorPool = vk_imgui_descriptor_pool,
		.MinImageCount = 2,
		.ImageCount = swapchain_images_count,
		.PipelineInfoMain = {
			.RenderPass = vk_imgui_render_pass,
		},
	};

	imgui_initialized = ImGui_ImplVulkan_Init(&init);
	return imgui_initialized;
}

void drawImGUI() {
	vkResetCommandBuffer(vk_imgui_command_buffer, 0);

	const VkCommandBufferBeginInfo command_buffer_begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};

	vkBeginCommandBuffer(vk_imgui_command_buffer, &command_buffer_begin);

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = vk_imgui_render_pass,
		.framebuffer = vk_imgui_framebuffers[vk_swapchain_current_image],
		.renderArea = { .extent = context.swapchain_extent },
	};

	vkCmdBeginRenderPass(vk_imgui_command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);

	ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), vk_imgui_command_buffer);

	vkCmdEndRenderPass(vk_imgui_command_buffer);

	vkEndCommandBuffer(vk_imgui_command_buffer);
}

bool rebuildSwapchain() {
	if (vkQueueWaitIdle(context.graphics_queue) != VK_SUCCESS) {
		return false;
	}

	vkb::SwapchainBuilder builder(context.physical_device, context.device, vk_surface,
	                              context.graphics_queue_index, context.graphics_queue_index);
	const uint32_t width = vk_swapchain_resize_require ? vk_swapchain_resize_width : context.swapchain_extent.width;
	const uint32_t height = vk_swapchain_resize_require ? vk_swapchain_resize_height : context.swapchain_extent.height;
	auto result = builder.set_desired_extent(width, height)
		.set_desired_format({context.swapchain_format, vk_swapchain_color_space})
		.set_desired_present_mode(VK_PRESENT_MODE_FIFO_KHR)
		.use_default_image_usage_flags()
		.set_old_swapchain(vk_swapchain)
		.build();
	if (!result) {
		std::cerr << result.error().message() << '\n';
		return false;
	}

	auto swapchain = result.value();
	if (swapchain.image_format != context.swapchain_format) {
		vkDestroySwapchainKHR(context.device, swapchain.swapchain, nullptr);
		std::cerr << "The swapchain format changed during resize\n";
		return false;
	}

	destroySwapchainTargets();
	vkDestroySwapchainKHR(context.device, vk_swapchain, nullptr);
	if (!useSwapchain(swapchain) || !createSceneFramebuffers() || !createImGuiFramebuffers() || !createPresentSemaphores()) {
		return false;
	}
	vk_swapchain_resize_require = false;
	return true;
}

} // namespace

Context context;

bool initialize(GLFWwindow* const window) {
	int width = 0, height = 0;
	glfwGetFramebufferSize(window, &width, &height);

	vkb::InstanceBuilder ib;

	auto ibr = ib.require_api_version(VK_API_VERSION_1_3)
				 .request_validation_layers()
				 .build();
	if (!ibr) {
		std::cerr << ibr.error().message() << '\n';
		return false;
	}

	auto vkb_instance = ibr.value();
	vk_instance = vkb_instance.instance;
	vk_api_version = vkb_instance.api_version;

	if (glfwCreateWindowSurface(vk_instance, window, nullptr, &vk_surface) != VK_SUCCESS) {
		const char *message = nullptr;
		glfwGetError(&message);
		std::cerr << message << '\n';
		return false;
	}

	vkb::PhysicalDeviceSelector pds(vkb_instance, vk_surface);

	const VkPhysicalDeviceVulkan13Features features = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
		.dynamicRendering = VK_TRUE,
	};
	auto pds_result = pds.prefer_gpu_device_type(vkb::PreferredDeviceType::discrete)
						 .set_minimum_version(1, 3)
						 .set_required_features_13(features)
						 .require_present()
						 .select();
	if (!pds_result) {
		std::cerr << pds_result.error().message() << '\n';
		return false;
	}

	auto vkb_physical_device = pds_result.value();

	vkb::DeviceBuilder db(vkb_physical_device);

	auto db_result = db.build();
	if (!db_result) {
		std::cerr << db_result.error().message() << '\n';
		return false;
	}

	auto vkb_device = db_result.value();

	context.physical_device = vkb_device.physical_device;
	context.device = vkb_device.device;

	if (auto result = vkb_device.get_queue(vkb::QueueType::graphics); result) {
		context.graphics_queue = result.value();
	} else {
		std::cerr << result.error().message() << '\n';
		return false;
	}

	if (auto result = vkb_device.get_queue_index(vkb::QueueType::graphics); result) {
		context.graphics_queue_index = result.value();
	} else {
		std::cerr << result.error().message() << '\n';
		return false;
	}

	const VmaAllocatorCreateInfo allocator = {
		.physicalDevice = context.physical_device,
		.device = context.device,
		.instance = vk_instance,
		.vulkanApiVersion = vk_api_version,
	};

	if (vmaCreateAllocator(&allocator, &context.allocator) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan Memory Allocator\n";
		return false;
	}

	vkb::SwapchainBuilder sb(vkb_device);

	auto sb_result = sb.set_desired_extent(static_cast<uint32_t>(width), static_cast<uint32_t>(height))
					   .use_default_format_selection()
					   .set_desired_present_mode(VK_PRESENT_MODE_FIFO_KHR)
					   .use_default_image_usage_flags()
					   .build();
	if (!sb_result) {
		std::cerr << sb_result.error().message() << '\n';
		return false;
	}

	auto swapchain = sb_result.value();
	if (!useSwapchain(swapchain)) {
		return false;
	}
	context.scene_samples = chooseSceneSamples();
	if (!createSceneRenderPass() || !createSceneFramebuffers() || !createPresentSemaphores()) {
		return false;
	}

	const VkSemaphoreCreateInfo semaphore = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
	const VkFenceCreateInfo fence = {
		.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
		.flags = VK_FENCE_CREATE_SIGNALED_BIT,
	};

	if (vkCreateSemaphore(context.device, &semaphore, nullptr,
						  &vk_semaphore_image_available) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan semaphore for available image\n";
		return false;
	}

	if (vkCreateFence(context.device, &fence, nullptr, &vk_fence_frame_in_flight) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan semaphore for image in flight\n";
		return false;
	}

	const VkCommandPoolCreateInfo command_pool = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = context.graphics_queue_index,
	};

	if (vkCreateCommandPool(context.device, &command_pool, nullptr, &vk_command_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan command pool\n";
		return false;
	}

	const VkCommandBufferAllocateInfo command_buffers = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = vk_command_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};

	if (vkAllocateCommandBuffers(context.device, &command_buffers, &vk_command_buffer) != VK_SUCCESS) {
		std::cerr << "Failed to allocate Vulkan command buffer\n";
		return false;
	}

	if (!initializeImGUI()) {
		std::cerr << "Failed to initialize ImGUI Vulkan rendering backend\n";
		return false;
	}

	return true;
}

void shutdown() {
	if (context.device != VK_NULL_HANDLE) {
		vkDeviceWaitIdle(context.device);
		if (imgui_initialized) {
			ImGui_ImplVulkan_Shutdown();
		}
		vkDestroyCommandPool(context.device, vk_imgui_command_pool, nullptr);
		vkDestroyCommandPool(context.device, vk_command_pool, nullptr);
		vkDestroyFence(context.device, vk_fence_frame_in_flight, nullptr);
		vkDestroySemaphore(context.device, vk_semaphore_image_available, nullptr);

		destroySwapchainTargets();
		vkDestroyRenderPass(context.device, vk_imgui_render_pass, nullptr);
		vkDestroyRenderPass(context.device, context.render_pass, nullptr);
		vkDestroyDescriptorPool(context.device, vk_imgui_descriptor_pool, nullptr);
		vkDestroySwapchainKHR(context.device, vk_swapchain, nullptr);
		if (context.allocator != VK_NULL_HANDLE) {
			vmaDestroyAllocator(context.allocator);
		}
		vkDestroyDevice(context.device, nullptr);
	}
	if (vk_instance != VK_NULL_HANDLE) {
		vkDestroySurfaceKHR(vk_instance, vk_surface, nullptr);
		vkDestroyInstance(vk_instance, nullptr);
	}
}

void resize(uint32_t width, uint32_t height) {
	if (width == 0 || height == 0) {
		return;
	}

	vk_swapchain_resize_width = width;
	vk_swapchain_resize_height = height;

	vk_swapchain_resize_require = true;
}

FrameData prepare() {
	if (vkWaitForFences(context.device, 1, &vk_fence_frame_in_flight, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
		return {};
	}

retry_acquire:
	switch (vkAcquireNextImageKHR(context.device, vk_swapchain, UINT64_MAX,
								  vk_semaphore_image_available, VK_NULL_HANDLE,
								  &vk_swapchain_current_image)) {
	case VK_SUCCESS:
		break;

	case VK_ERROR_OUT_OF_DATE_KHR:
		if (!rebuildSwapchain()) {
			return {};
		}
		goto retry_acquire;

	case VK_SUBOPTIMAL_KHR:
		std::cerr << "Swapchain is suboptimal for rendering!\n";
		break;

	default:
		std::cerr << "Failed to present Vulkan swapchain image\n";
		return {};
	}

	vkResetFences(context.device, 1, &vk_fence_frame_in_flight);

	return {
		.framebuffer = vk_framebuffers[vk_swapchain_current_image],
		.command_buffer = vk_command_buffer,
	};
}

bool submitAndPresent() {
	drawImGUI();

	const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
	const VkCommandBuffer command_buffers[] = {
		vk_command_buffer,
		vk_imgui_command_buffer,
	};

	const VkSubmitInfo submit = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.waitSemaphoreCount = 1,
		.pWaitSemaphores = &vk_semaphore_image_available,
		.pWaitDstStageMask = &stage,
		.commandBufferCount = sizeof(command_buffers) / sizeof(command_buffers[0]),
		.pCommandBuffers = command_buffers,
		.signalSemaphoreCount = 1,
		.pSignalSemaphores = &vk_semaphores_image_finished[vk_swapchain_current_image],
	};

	if (vkQueueSubmit(context.graphics_queue, 1, &submit, vk_fence_frame_in_flight) != VK_SUCCESS) {
		std::cerr << "Failed to submit Vulkan frame\n";
		return false;
	}

	const VkPresentInfoKHR present = {
		.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
		.waitSemaphoreCount = 1,
		.pWaitSemaphores = &vk_semaphores_image_finished[vk_swapchain_current_image],
		.swapchainCount = 1,
		.pSwapchains = &vk_swapchain,
		.pImageIndices = &vk_swapchain_current_image,
	};

	VkResult result = vkQueuePresentKHR(context.graphics_queue, &present);
	if (result == VK_ERROR_OUT_OF_DATE_KHR || result == VK_SUBOPTIMAL_KHR) {
		return rebuildSwapchain();
	}

	if (result != VK_SUCCESS) {
		std::cerr << "Failed to present Vulkan swapchain image\n";
		return false;
	}
	return !vk_swapchain_resize_require || rebuildSwapchain();
}

} // namespace graphics::internal
