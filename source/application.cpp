#include "application.hpp"

#include <imgui.h>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numbers>
#include <vector>

namespace application {

namespace {

std::filesystem::path resolveShaderPath(const char* executable_path, const std::filesystem::path& relative_path) {
	const std::filesystem::path executable = std::filesystem::absolute(std::filesystem::path(executable_path));
	const std::filesystem::path executable_dir = executable.parent_path();
	const std::filesystem::path cwd = std::filesystem::current_path();

	for (const auto& base : {cwd, cwd.parent_path(), cwd.parent_path().parent_path(), executable_dir, executable_dir.parent_path(), executable_dir.parent_path().parent_path()}) {
		const std::filesystem::path candidate = std::filesystem::absolute(base / relative_path);
		std::error_code ec;
		if (std::filesystem::exists(candidate, ec) && std::filesystem::is_regular_file(candidate, ec)) {
			return candidate;
		}
	}

	return std::filesystem::absolute(executable_dir / relative_path);
}

struct Vertex {
	float position[3];
	float color[3];
};

VkBuffer vk_vertex_buffer;
VmaAllocation vk_vertex_buffer_allocation;
Vertex* vk_vertex_buffer_memory;

VkBuffer vk_index_buffer;
VmaAllocation vk_index_buffer_allocation;
uint32_t* vk_index_buffer_memory;

VkPipelineLayout vk_pipeline_layout;
VkPipeline vk_pipeline;

const VkClearValue clear_values[] = {
	VkClearValue{.color = {0.0f, 0.0f, 0.0f, 1.0f}},
	VkClearValue{.depthStencil = {1.0f, 0}}
};

// The golden-ratio coordinates are normalized to a sphere of radius 1.
constexpr float X = 0.525731f;
constexpr float Z = 0.850651f;

constexpr Vertex makeVertex(float x, float y, float z) {
	// Map local coordinates from [-1, 1] to RGB components in [0, 1].
	return {{x, y, z}, {(x + 1.0f) / 2.0f, (y + 1.0f) / 2.0f, (z + 1.0f) / 2.0f}};
}

constexpr Vertex vertices[] = {
	makeVertex(-X, 0,  Z), makeVertex( X, 0,  Z),
	makeVertex(-X, 0, -Z), makeVertex( X, 0, -Z),
	makeVertex(0,  Z,  X), makeVertex(0,  Z, -X),
	makeVertex(0, -Z,  X), makeVertex(0, -Z, -X),
	makeVertex( Z,  X, 0), makeVertex(-Z,  X, 0),
	makeVertex( Z, -X, 0), makeVertex(-Z, -X, 0),
};

constexpr uint32_t indices[] = {
    0,1,4,  0,4,9,  9,4,5,  4,8,5,  4,1,8,
    8,1,10, 8,10,3, 5,8,3,  5,3,2,  2,3,7,
    7,3,10, 7,10,6, 7,6,11, 11,6,0, 0,6,1,
    6,10,1, 9,11,0, 9,2,11, 9,5,2,  7,11,2
};



constexpr float field_of_view = std::numbers::pi_v<float> / 4.0f;
constexpr float camera_distance = 4.5f;
constexpr float near_plane = 0.1f;
constexpr float far_plane = 100.0f;

struct Matrix4 {
	// Column-major layout matches GLSL's mat4.
	float elements[4][4] = {};

	static Matrix4 scale(float x, float y, float z) {
		Matrix4 result;
		result.elements[0][0] = x;
		result.elements[1][1] = y;
		result.elements[2][2] = z;
		result.elements[3][3] = 1.0f;
		return result;
	}

	static Matrix4 translate(float x, float y, float z) {
		Matrix4 result = scale(1.0f, 1.0f, 1.0f);
		result.elements[3][0] = x;
		result.elements[3][1] = y;
		result.elements[3][2] = z;
		return result;
	}

	static Matrix4 rotate(float angle, int axis) {
		Matrix4 result = scale(1.0f, 1.0f, 1.0f);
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

	static Matrix4 perspective(float aspect) {
		const float focal_length = 1.0f / std::tan(field_of_view / 2.0f);
		Matrix4 result;
		result.elements[0][0] = focal_length / aspect;
		result.elements[1][1] = -focal_length;
		result.elements[2][2] = far_plane / (near_plane - far_plane);
		result.elements[2][3] = -1.0f;
		result.elements[3][2] = near_plane * result.elements[2][2];
		return result;
	}

	static Matrix4 orthographic(float aspect) {
		const float half_height = camera_distance * std::tan(field_of_view / 2.0f);
		Matrix4 result = scale(1.0f / (half_height * aspect), -1.0f / half_height,
		                       1.0f / (near_plane - far_plane));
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

struct SceneSettings {
	int projection = 0;
	float position[3] = {};
	float rotation[3] = {};
	float scale[3] = {1.0f, 1.0f, 1.0f};
	bool playing = true;
	float speed = 1.0f;
	float path_width = 0.7f;
	float path_height = 0.4f;
	float tint[3] = {1.0f, 1.0f, 1.0f};
};

SceneSettings scene;
double animation_phase = 0.0;

struct alignas(16) GlobalUniforms {
	Matrix4 matrix;
	float tint[4];
};

static_assert(offsetof(GlobalUniforms, tint) == 64);
static_assert(sizeof(GlobalUniforms) == 80);

GlobalUniforms sceneUniforms(float aspect) {
	const Matrix4 projection = scene.projection == 0
		? Matrix4::perspective(aspect)
		: Matrix4::orthographic(aspect);
	const Matrix4 view = Matrix4::translate(0.0f, 0.0f, -camera_distance);

	const float phase = static_cast<float>(animation_phase);
	// The two frequencies in X and Y form a figure eight. Z adds depth.
	const Matrix4 translation = Matrix4::translate(
		scene.position[0] + scene.path_width * std::sin(phase),
		scene.position[1] + scene.path_height * std::sin(2.0f * phase),
		scene.position[2] + 0.5f * scene.path_width * (1.0f - std::cos(phase)));

	constexpr float radians_per_degree = std::numbers::pi_v<float> / 180.0f;
	const Matrix4 rotation_x = Matrix4::rotate(scene.rotation[0] * radians_per_degree + 0.5f * std::sin(phase), 0);
	const Matrix4 rotation_y = Matrix4::rotate(scene.rotation[1] * radians_per_degree + phase, 1);
	const Matrix4 rotation_z = Matrix4::rotate(scene.rotation[2] * radians_per_degree + 0.3f * std::sin(2.0f * phase), 2);
	const Matrix4 scale = Matrix4::scale(scene.scale[0], scene.scale[1], scene.scale[2]);
	const Matrix4 model = translation * rotation_z * rotation_y * rotation_x * scale;

	return {projection * view * model, {scene.tint[0], scene.tint[1], scene.tint[2], 1.0f}};
}

VkBuffer vk_uniform_buffer_global;
VmaAllocation vk_uniform_buffer_global_allocation;
void* vk_uniform_buffer_global_memory;


VkDescriptorSetLayout vk_descriptor_set_layout;
VkDescriptorPool vk_descriptor_pool;
VkDescriptorSet vk_descriptor_set;

VkShaderModule loadShaderModule(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file.is_open()) {
		std::cerr << "Failed to open shader file: " << path << '\n';
		return VK_NULL_HANDLE;
	}

	const size_t size = static_cast<size_t>(file.tellg());
	std::vector<uint32_t> buffer(size / sizeof(uint32_t));

	file.seekg(0);
	file.read(reinterpret_cast<char*>(buffer.data()), size);
	file.close();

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
	const auto vertex_shader_path = resolveShaderPath(executable_path, "shaders/shader.vert.spv");
	const auto fragment_shader_path = resolveShaderPath(executable_path, "shaders/shader.frag.spv");

	const VkBufferCreateInfo vertex_buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = sizeof(vertices),
		.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo vertex_buffer_alloc_info = {
		.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (vmaCreateBuffer(graphics::internal::context.allocator, &vertex_buffer_info, &vertex_buffer_alloc_info, &vk_vertex_buffer, &vk_vertex_buffer_allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create vertex buffer\n";
		return false;
	}

	if (vmaMapMemory(graphics::internal::context.allocator, vk_vertex_buffer_allocation, reinterpret_cast<void**>(&vk_vertex_buffer_memory)) != VK_SUCCESS) {
		std::cerr << "Failed to map vertex buffer memory\n";
		return false;
	}

	std::memcpy(vk_vertex_buffer_memory, vertices, sizeof(vertices));
	if (vmaFlushAllocation(graphics::internal::context.allocator, vk_vertex_buffer_allocation, 0, sizeof(vertices)) != VK_SUCCESS) {
		return false;
	}

	const VkBufferCreateInfo index_buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = sizeof(indices),
		.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo index_buffer_alloc_info = {
		.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (vmaCreateBuffer(graphics::internal::context.allocator, &index_buffer_info, &index_buffer_alloc_info, &vk_index_buffer, &vk_index_buffer_allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create index buffer\n";
		return false;
	}

	if (vmaMapMemory(graphics::internal::context.allocator, vk_index_buffer_allocation, reinterpret_cast<void**>(&vk_index_buffer_memory)) != VK_SUCCESS) {
		std::cerr << "Failed to map index buffer memory\n";
		return false;
	}

	std::memcpy(vk_index_buffer_memory, indices, sizeof(indices));
	if (vmaFlushAllocation(graphics::internal::context.allocator, vk_index_buffer_allocation, 0, sizeof(indices)) != VK_SUCCESS) {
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
			.offset = offsetof(Vertex, color),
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
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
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

	const VkDescriptorSetLayoutBinding descriptor_set_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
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
	const VkShaderModule vertex_shader = loadShaderModule(vertex_shader_path.string().c_str());
	if (vertex_shader == VK_NULL_HANDLE) {
		return false;
	}
	const VkShaderModule fragment_shader = loadShaderModule(fragment_shader_path.string().c_str());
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
		{
			.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 4,
		}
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
	const VkWriteDescriptorSet descriptor_writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = vk_descriptor_set,
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &global_uniform_buffer_descriptor,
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

	if (vk_vertex_buffer != VK_NULL_HANDLE) {
		if (vk_vertex_buffer_memory != nullptr) {
			vmaUnmapMemory(context.allocator, vk_vertex_buffer_allocation);
			vk_vertex_buffer_memory = nullptr;
		}
		vmaDestroyBuffer(context.allocator, vk_vertex_buffer, vk_vertex_buffer_allocation);
		vk_vertex_buffer = VK_NULL_HANDLE;
		vk_vertex_buffer_allocation = nullptr;
	}
	if (vk_index_buffer != VK_NULL_HANDLE) {
		if (vk_index_buffer_memory != nullptr) {
			vmaUnmapMemory(context.allocator, vk_index_buffer_allocation);
			vk_index_buffer_memory = nullptr;
		}
		vmaDestroyBuffer(context.allocator, vk_index_buffer, vk_index_buffer_allocation);
		vk_index_buffer = VK_NULL_HANDLE;
		vk_index_buffer_allocation = nullptr;
	}

	vkDestroyDescriptorPool(context.device, vk_descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, vk_descriptor_set_layout, nullptr);
	vmaDestroyBuffer(context.allocator, vk_uniform_buffer_global, vk_uniform_buffer_global_allocation);
}

void update(double time) {
	static double previous_time = time;
	const double delta_time = time - previous_time;
	previous_time = time;

	ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(320, 0), ImGuiCond_FirstUseEver);
	if (ImGui::Begin("Lab 1 - Icosahedron")) {
		const char* projections[] = {"Perspective", "Orthographic"};
		ImGui::PushItemWidth(200);
		ImGui::Combo("Projection", &scene.projection, projections, static_cast<int>(std::size(projections)));

		ImGui::SeparatorText("Transform");
		ImGui::DragFloat3("Position XYZ", scene.position, 0.02f);
		ImGui::DragFloat3("Rotation XYZ", scene.rotation, 1.0f, 0.0f, 0.0f, "%.0f deg");
		ImGui::DragFloat3("Scale XYZ", scene.scale, 0.01f, 0.1f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);

		ImGui::SeparatorText("Animation");
		if (ImGui::Button(scene.playing ? "Pause" : "Play", ImVec2(76, 0))) {
			scene.playing = !scene.playing;
		}
		ImGui::SliderFloat("Speed", &scene.speed, 0.1f, 3.0f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat("Path width", &scene.path_width, 0.0f, 1.5f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
		ImGui::SliderFloat("Path height", &scene.path_height, 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);

		ImGui::SeparatorText("Color");
		ImGui::ColorEdit3("Tint", scene.tint);
		ImGui::PopItemWidth();
	}
	ImGui::End();

	if (scene.playing) {
		animation_phase = std::fmod(animation_phase + delta_time * scene.speed, 2.0 * std::numbers::pi);
	}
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

	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, vk_pipeline_layout, 0, 1, &vk_descriptor_set, 0, nullptr);

	const VkDeviceSize vertex_buffer_offset = 0;
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vk_vertex_buffer, &vertex_buffer_offset);
	vkCmdBindIndexBuffer(fd.command_buffer, vk_index_buffer, 0, VK_INDEX_TYPE_UINT32);

	vkCmdDrawIndexed(fd.command_buffer, static_cast<uint32_t>(std::size(indices)), 1, 0, 0, 0);

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
