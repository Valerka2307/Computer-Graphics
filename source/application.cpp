#include "application.hpp"
#include "scene_assets.hpp"

#include <imgui.h>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numbers>
#include <span>
#include <vector>

namespace application {

namespace {

std::filesystem::path resolveAssetPath(const char* executable_path, const std::filesystem::path& relative_path) {
	const std::filesystem::path executable = std::filesystem::absolute(std::filesystem::path(executable_path));
	const std::filesystem::path executable_dir = executable.parent_path();
	const std::filesystem::path cwd = std::filesystem::current_path();

	for (const auto& base : {executable_dir, executable_dir.parent_path(), executable_dir.parent_path().parent_path(), cwd, cwd.parent_path(), cwd.parent_path().parent_path()}) {
		const std::filesystem::path candidate = std::filesystem::absolute(base / relative_path);
		std::error_code ec;
		if (std::filesystem::exists(candidate, ec) && std::filesystem::is_regular_file(candidate, ec)) {
			return candidate;
		}
	}

	return std::filesystem::absolute(executable_dir / relative_path);
}

struct Vec3 {
	float x, y, z;

	Vec3 operator-(const Vec3& other) const {
		return {x - other.x, y - other.y, z - other.z};
	}
};

struct Vertex {
	Vec3 position;
	Vec3 normal;
	float uv[2];
};

graphics::internal::SceneAssets assets;

VkPipelineLayout vk_pipeline_layout;
VkPipeline vk_pipeline;

const VkClearValue clear_values[] = {
	VkClearValue{.color = {0.012f, 0.018f, 0.033f, 1.0f}},
	VkClearValue{.depthStencil = {1.0f, 0}}
};

// The golden-ratio coordinates are normalized to a sphere of radius 1.
constexpr float X = 0.525731f;
constexpr float Z = 0.850651f;

constexpr Vec3 positions[] = {
	{-X, 0,  Z}, { X, 0,  Z},
	{-X, 0, -Z}, { X, 0, -Z},
	{0,  Z,  X}, {0,  Z, -X},
	{0, -Z,  X}, {0, -Z, -X},
	{ Z,  X, 0}, {-Z,  X, 0},
	{ Z, -X, 0}, {-Z, -X, 0},
};

constexpr uint32_t face_indices[] = {
    0,1,4,  0,4,9,  9,4,5,  4,8,5,  4,1,8,
    8,1,10, 8,10,3, 5,8,3,  5,3,2,  2,3,7,
    7,3,10, 7,10,6, 7,6,11, 11,6,0, 0,6,1,
    6,10,1, 9,11,0, 9,2,11, 9,5,2,  7,11,2
};



constexpr auto vertex_count = static_cast<uint32_t>(std::size(face_indices));

struct Mesh {
	std::array<Vertex, vertex_count> vertices;
	std::array<uint16_t, vertex_count> indices;
};

Mesh makeIcosahedron() {
	constexpr uint32_t columns = 5;
	constexpr uint32_t rows = 4;
	static_assert(vertex_count == columns * rows * 3);
	Mesh mesh;
	for (uint32_t i = 0; i < vertex_count; i += 3) {
		const Vec3 a = positions[face_indices[i]];
		const Vec3 b = positions[face_indices[i + 1]];
		const Vec3 c = positions[face_indices[i + 2]];
		const Vec3 ab = b - a;
		const Vec3 ac = c - a;
		const Vec3 cross = {
			ab.y * ac.z - ab.z * ac.y,
			ab.z * ac.x - ab.x * ac.z,
			ab.x * ac.y - ab.y * ac.x,
		};
		const float length = std::sqrt(cross.x * cross.x + cross.y * cross.y + cross.z * cross.z);
		const Vec3 normal = {cross.x / length, cross.y / length, cross.z / length};

		// Each consecutive face uses one padded cell of the 5 by 4 PNG atlas.
		// Corners are unique because faces have different normals and UVs.
		const uint32_t face = i / 3;
		const float column = static_cast<float>(face % columns);
		const float row = static_cast<float>(face / columns);
		mesh.vertices[i] = {a, normal, {(column + 0.10f) / columns, (row + 0.72f) / rows}};
		mesh.vertices[i + 1] = {b, normal, {(column + 0.90f) / columns, (row + 0.72f) / rows}};
		mesh.vertices[i + 2] = {c, normal, {(column + 0.50f) / columns, (row + 0.16f) / rows}};
		mesh.indices[i] = static_cast<uint16_t>(i);
		mesh.indices[i + 1] = static_cast<uint16_t>(i + 1);
		mesh.indices[i + 2] = static_cast<uint16_t>(i + 2);
	}
	return mesh;
}

constexpr float radians_per_degree = std::numbers::pi_v<float> / 180.0f;
constexpr float near_plane = 0.1f;
constexpr float far_plane = 100.0f;

struct Matrix4 {
	// Column-major layout matches GLSL's mat4.
	float elements[4][4] = {};

	static Matrix4 identity() {
		Matrix4 result;
		result.elements[0][0] = 1.0f;
		result.elements[1][1] = 1.0f;
		result.elements[2][2] = 1.0f;
		result.elements[3][3] = 1.0f;
		return result;
	}

	static Matrix4 translate(float x, float y, float z) {
		Matrix4 result = identity();
		result.elements[3][0] = x;
		result.elements[3][1] = y;
		result.elements[3][2] = z;
		return result;
	}

	static Matrix4 rotate(float angle, int axis) {
		Matrix4 result = identity();
		const int first = (axis + 1) % 3;
		const int second = (axis + 2) % 3;
		const float cosine = std::cos(angle);
		const float sine = std::sin(angle);
		result.elements[first][first] = cosine;
		result.elements[second][second] = cosine;
		result.elements[first][second] = sine;
		result.elements[second][first] = -sine;
		return result;
	}

	static Matrix4 perspective(float field_of_view, float aspect) {
		const float focal_length = 1.0f / std::tan(field_of_view / 2.0f);
		Matrix4 result;
		result.elements[0][0] = focal_length / aspect;
		result.elements[1][1] = -focal_length;
		result.elements[2][2] = far_plane / (near_plane - far_plane);
		result.elements[2][3] = -1.0f;
		result.elements[3][2] = near_plane * result.elements[2][2];
		return result;
	}

	Matrix4 operator*(const Matrix4& other) const {
		Matrix4 result;
		for (int column = 0; column < 4; ++column) {
			for (int row = 0; row < 4; ++row) {
				for (int term = 0; term < 4; ++term) {
					result.elements[column][row] += elements[term][row] * other.elements[column][term];
				}
			}
		}
		return result;
	}
};

struct Camera {
	float position[3] = {0.0f, 0.95f, 6.4f};
	float rotation[3] = {-8.4f, 10.0f, 0.0f};
	float field_of_view = 40.0f;
};

Camera camera;
float light_azimuth = -40.0f;
float light_elevation = 46.0f;
float light_color[3] = {1.0f, 0.96f, 0.88f};
float light_intensity = 0.95f;
float ambient_color[3] = {0.65f, 0.74f, 1.0f};
float ambient_intensity = 0.28f;
float specular_color[3] = {0.55f, 0.60f, 0.65f};
float shininess = 28.0f;

const Matrix4 models[] = {
	Matrix4::translate(-1.14f, 0.0f, 0.0f) * Matrix4::rotate(20.0f * radians_per_degree, 1),
	Matrix4::translate(1.20f, 0.05f, -0.35f) * Matrix4::rotate(-34.0f * radians_per_degree, 1)
		* Matrix4::rotate(18.0f * radians_per_degree, 0),
};

struct alignas(16) GlobalUniforms {
	Matrix4 view_projection;
	float camera_position[4];
	float light_direction_intensity[4];
	float light_color[4];
	float ambient_color_intensity[4];
};

struct alignas(16) ModelUniforms {
	Matrix4 transform;
	float specular_color_shininess[4];
};

static_assert(offsetof(GlobalUniforms, camera_position) == 64);
static_assert(sizeof(GlobalUniforms) == 128);
static_assert(offsetof(ModelUniforms, specular_color_shininess) == 64);
static_assert(sizeof(ModelUniforms) == 80);

GlobalUniforms sceneUniforms(float aspect) {
	const Matrix4 projection = Matrix4::perspective(camera.field_of_view * radians_per_degree, aspect);
	// The view matrix is the inverse of the camera's translation and yaw/pitch/roll.
	const Matrix4 view = Matrix4::rotate(-camera.rotation[2] * radians_per_degree, 2)
		* Matrix4::rotate(-camera.rotation[0] * radians_per_degree, 0)
		* Matrix4::rotate(-camera.rotation[1] * radians_per_degree, 1)
		* Matrix4::translate(-camera.position[0], -camera.position[1], -camera.position[2]);
	const float azimuth = light_azimuth * radians_per_degree;
	const float elevation = light_elevation * radians_per_degree;
	const float horizontal = std::cos(elevation);

	return {
		.view_projection = projection * view,
		.camera_position = {camera.position[0], camera.position[1], camera.position[2], 0.0f},
		.light_direction_intensity = {horizontal * std::sin(azimuth), std::sin(elevation),
		                              horizontal * std::cos(azimuth), light_intensity},
		.light_color = {light_color[0], light_color[1], light_color[2], 0.0f},
		.ambient_color_intensity = {ambient_color[0], ambient_color[1], ambient_color[2], ambient_intensity},
	};
}

VkBuffer vk_uniform_buffer_global;
VmaAllocation vk_uniform_buffer_global_allocation;
void* vk_uniform_buffer_global_memory;

VkBuffer vk_uniform_buffer_models;
VmaAllocation vk_uniform_buffer_models_allocation;
std::byte* vk_uniform_buffer_models_memory;
VkDeviceSize model_stride;

VkDescriptorSetLayout vk_descriptor_set_layout;
VkDescriptorPool vk_descriptor_pool;
VkDescriptorSet vk_descriptor_set;

VkShaderModule loadShaderModule(const std::filesystem::path& path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file.is_open()) {
		std::cerr << "Failed to open shader file: " << path << '\n';
		return VK_NULL_HANDLE;
	}

	const std::streamoff length = file.tellg();
	if (length <= 0 || length % sizeof(uint32_t) != 0) {
		std::cerr << "Invalid SPIR-V file " << path << '\n';
		return VK_NULL_HANDLE;
	}
	const auto size = static_cast<size_t>(length);
	std::vector<uint32_t> buffer(size / sizeof(uint32_t));

	file.seekg(0);
	if (!file.read(reinterpret_cast<char*>(buffer.data()), length)) {
		std::cerr << "Failed to read shader file " << path << '\n';
		return VK_NULL_HANDLE;
	}

	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = buffer.data(),
	};

	VkShaderModule result = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &info, nullptr, &result) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module from: " << path << '\n';
		return VK_NULL_HANDLE;
	}

	return result;
}

} // namespace

bool initialize(const char* executable_path) {
	const auto vertex_shader_path = resolveAssetPath(executable_path, "shaders/shader.vert.spv");
	const auto fragment_shader_path = resolveAssetPath(executable_path, "shaders/shader.frag.spv");
	const auto texture_path = resolveAssetPath(executable_path, "textures/icosahedron-atlas.png");
	const auto& context = graphics::internal::context;
	const auto mesh = makeIcosahedron();
	if (!graphics::internal::uploadSceneAssets(assets, std::as_bytes(std::span{mesh.vertices}),
	                                           std::as_bytes(std::span{mesh.indices}), texture_path)) {
		std::cerr << "Failed to upload the scene assets\n";
		return false;
	}

	const VkVertexInputBindingDescription vertex_bindings[] = {
		{
			.binding = 0,
			.stride = sizeof(Vertex),
			.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
		},
	};

	const VkVertexInputAttributeDescription vertex_attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, normal),
		},
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = offsetof(Vertex, uv),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = sizeof(vertex_bindings) / sizeof(vertex_bindings[0]),
		.pVertexBindingDescriptions = vertex_bindings,
		.vertexAttributeDescriptionCount = sizeof(vertex_attributes) / sizeof(vertex_attributes[0]),
		.pVertexAttributeDescriptions = vertex_attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};

	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = static_cast<uint32_t>(std::size(dynamic_states)),
		.pDynamicStates = dynamic_states,
	};

	const VkPipelineRasterizationStateCreateInfo rasterizer = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = context.scene_samples,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};

	const VkPipelineColorBlendAttachmentState color_blend_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blending = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &color_blend_attachment,
	};

	const VkBufferCreateInfo global_uniform_buffer = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = sizeof(GlobalUniforms),
		.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo global_uniform_buffer_allocation = {
		.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};
	VmaAllocationInfo uniform_allocation_info = {};
	if (vmaCreateBuffer(graphics::internal::context.allocator, &global_uniform_buffer, &global_uniform_buffer_allocation,
	                    &vk_uniform_buffer_global, &vk_uniform_buffer_global_allocation, &uniform_allocation_info) != VK_SUCCESS) {
		return false;
	}
	vk_uniform_buffer_global_memory = uniform_allocation_info.pMappedData;

	VkPhysicalDeviceProperties properties;
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const VkDeviceSize alignment = properties.limits.minUniformBufferOffsetAlignment;
	model_stride = ((sizeof(ModelUniforms) + alignment - 1) / alignment) * alignment;
	VkBufferCreateInfo models_buffer = global_uniform_buffer;
	models_buffer.size = model_stride * std::size(models);
	VmaAllocationInfo models_mapping = {};
	if (vmaCreateBuffer(context.allocator, &models_buffer, &global_uniform_buffer_allocation,
	                    &vk_uniform_buffer_models, &vk_uniform_buffer_models_allocation, &models_mapping) != VK_SUCCESS) {
		return false;
	}
	vk_uniform_buffer_models_memory = static_cast<std::byte*>(models_mapping.pMappedData);

	const VkDescriptorSetLayoutBinding descriptor_set_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo descriptor_set_layout = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = sizeof(descriptor_set_bindings) / sizeof(descriptor_set_bindings[0]),
		.pBindings = descriptor_set_bindings,
	};
	if (vkCreateDescriptorSetLayout(graphics::internal::context.device, &descriptor_set_layout, nullptr, &vk_descriptor_set_layout) != VK_SUCCESS) return false;

	const VkPipelineLayoutCreateInfo pipeline_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &vk_descriptor_set_layout,
	};

	if (vkCreatePipelineLayout(graphics::internal::context.device, &pipeline_layout_info, nullptr, &vk_pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create pipeline layout\n";
		return false;
	}

	const VkDevice device = graphics::internal::context.device;
	const VkShaderModule vertex_shader = loadShaderModule(vertex_shader_path);
	if (vertex_shader == VK_NULL_HANDLE) {
		return false;
	}
	const VkShaderModule fragment_shader = loadShaderModule(fragment_shader_path);
	if (fragment_shader == VK_NULL_HANDLE) {
		vkDestroyShaderModule(device, vertex_shader, nullptr);
		return false;
	}
	const VkPipelineShaderStageCreateInfo shader_stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader,
			.pName = "main",
		},
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = shader_stages,
		.pVertexInputState = &vertex_input_state,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterizer,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blending,
		.pDynamicState = &dynamic_state,
		.layout = vk_pipeline_layout,
		.renderPass = graphics::internal::context.render_pass,
		.subpass = 0,
	};

	const VkResult pipeline_result = vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &vk_pipeline);
	vkDestroyShaderModule(device, vertex_shader, nullptr);
	vkDestroyShaderModule(device, fragment_shader, nullptr);
	if (pipeline_result != VK_SUCCESS) {
		std::cerr << "Failed to create graphics pipeline\n";
		return false;
	}

	const VkDescriptorPoolSize descriptor_pool_sizes[] = {
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1},
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
	};

	const VkDescriptorPoolCreateInfo descriptor_pool = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = sizeof(descriptor_pool_sizes) / sizeof(descriptor_pool_sizes[0]),
		.pPoolSizes = descriptor_pool_sizes,
	};
	if (vkCreateDescriptorPool(graphics::internal::context.device, &descriptor_pool, nullptr, &vk_descriptor_pool) != VK_SUCCESS) return false;

	const VkDescriptorSetAllocateInfo descriptor_set = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = vk_descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &vk_descriptor_set_layout,
	};
	if (vkAllocateDescriptorSets(graphics::internal::context.device, &descriptor_set, &vk_descriptor_set) != VK_SUCCESS) return false;


	const VkDescriptorBufferInfo global_uniform_buffer_descriptor = {
		.buffer = vk_uniform_buffer_global,
		.offset = 0,
		.range = sizeof(GlobalUniforms),
	};
	const VkDescriptorBufferInfo model_uniform_buffer_descriptor = {
		.buffer = vk_uniform_buffer_models,
		.range = sizeof(ModelUniforms),
	};
	const VkDescriptorImageInfo albedo_descriptor = {
		.sampler = assets.albedo_sampler,
		.imageView = assets.albedo_view,
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	const VkWriteDescriptorSet descriptor_writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = vk_descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &global_uniform_buffer_descriptor,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = vk_descriptor_set,
			.dstBinding = 1,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &model_uniform_buffer_descriptor,
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = vk_descriptor_set,
			.dstBinding = 2,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &albedo_descriptor,
		},
	};
	vkUpdateDescriptorSets(graphics::internal::context.device, sizeof(descriptor_writes) / sizeof(descriptor_writes[0]), descriptor_writes, 0, nullptr);

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	if (vk_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, vk_pipeline, nullptr);
		vk_pipeline = VK_NULL_HANDLE;
	}
	if (vk_pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, vk_pipeline_layout, nullptr);
		vk_pipeline_layout = VK_NULL_HANDLE;
	}

	vkDestroyDescriptorPool(context.device, vk_descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, vk_descriptor_set_layout, nullptr);
	graphics::internal::destroySceneAssets(assets);
	vmaDestroyBuffer(context.allocator, vk_uniform_buffer_models, vk_uniform_buffer_models_allocation);
	vmaDestroyBuffer(context.allocator, vk_uniform_buffer_global, vk_uniform_buffer_global_allocation);
}

void update() {
	ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(365, 0), ImGuiCond_FirstUseEver);
	if (ImGui::Begin("Lab 3 - Texture Mapping")) {
		ImGui::PushItemWidth(212);
		ImGui::SeparatorText("Camera");
		ImGui::DragFloat3("Position XYZ", camera.position, 0.025f, 0.0f, 0.0f, "%.2f");
		ImGui::DragFloat3("Pitch / Yaw / Roll", camera.rotation, 0.5f, 0.0f, 0.0f, "%.1f deg");
		ImGui::SliderFloat("Vertical FOV", &camera.field_of_view, 20.0f, 100.0f, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
		if (ImGui::Button("Reset camera")) {
			camera = Camera{};
		}

		ImGui::SeparatorText("Directional light");
		ImGui::SliderFloat("Azimuth", &light_azimuth, -180.0f, 180.0f, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat("Elevation", &light_elevation, -90.0f, 90.0f, "%.0f deg", ImGuiSliderFlags_AlwaysClamp);
		ImGui::ColorEdit3("Light color", light_color);
		ImGui::SliderFloat("Light intensity", &light_intensity, 0.0f, 2.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);

		ImGui::SeparatorText("Ambient light");
		ImGui::ColorEdit3("Ambient color", ambient_color);
		ImGui::SliderFloat("Ambient intensity", &ambient_intensity, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);

		ImGui::SeparatorText("Material");
		ImGui::ColorEdit3("Specular color", specular_color);
		ImGui::SliderFloat("Shininess", &shininess, 1.0f, 128.0f, "%.0f",
		                   ImGuiSliderFlags_Logarithmic | ImGuiSliderFlags_AlwaysClamp);
		ImGui::PopItemWidth();

		ImGui::Spacing();
		ImGui::TextDisabled("Albedo atlas: %u mip levels", assets.mip_levels);
		ImGui::TextDisabled("MSAA: %ux", static_cast<unsigned>(graphics::internal::context.scene_samples));
	}
	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	const auto& context = graphics::internal::context;
	const VkExtent2D extent = context.swapchain_extent;
	const float width = static_cast<float>(extent.width);
	const float height = static_cast<float>(extent.height);

	// prepare() has waited for the previous frame to finish reading the uniform buffer.
	const GlobalUniforms uniforms = sceneUniforms(width / height);
	std::memcpy(vk_uniform_buffer_global_memory, &uniforms, sizeof(uniforms));
	vmaFlushAllocation(context.allocator, vk_uniform_buffer_global_allocation, 0, sizeof(uniforms));
	for (size_t i = 0; i < std::size(models); ++i) {
		const ModelUniforms model_uniforms = {
			.transform = models[i],
			.specular_color_shininess = {specular_color[0], specular_color[1], specular_color[2], shininess},
		};
		std::memcpy(vk_uniform_buffer_models_memory + i * model_stride, &model_uniforms, sizeof(model_uniforms));
	}
	vmaFlushAllocation(context.allocator, vk_uniform_buffer_models_allocation, 0, model_stride * std::size(models));

	vkResetCommandBuffer(fd.command_buffer, 0);
	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = {.extent = extent},
		.clearValueCount = sizeof(clear_values) / sizeof(clear_values[0]),
		.pClearValues = clear_values,
	};

	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_pipeline);

	const VkViewport viewport = {.width = width, .height = height, .maxDepth = 1.0f};
	const VkRect2D scissor = {.extent = extent};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

	const VkDeviceSize vertex_buffer_offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &assets.vertex_buffer, &vertex_buffer_offset);
	vkCmdBindIndexBuffer(fd.command_buffer, assets.index_buffer, 0, VK_INDEX_TYPE_UINT16);
	for (size_t i = 0; i < std::size(models); ++i) {
		const auto dynamic_offset = static_cast<uint32_t>(i * model_stride);
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_pipeline_layout, 0, 1,
		                        &vk_descriptor_set, 1, &dynamic_offset);
		vkCmdDrawIndexed(fd.command_buffer, vertex_count, 1, 0, 0, 0);
	}

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
