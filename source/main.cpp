#include <cstdint>
#include <climits>

#include <iostream>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_vulkan.h>

#include "graphics_internal.hpp"
#include "application.hpp"

namespace {

constexpr int32_t default_window_width = 1280;
constexpr int32_t default_window_height = 720;

constexpr char default_window_title[] = "Lab 4 - Shadow Mapping";

GLFWwindow* glfw_window;

} // namespace

int main(int argc, char** argv) {
	int status = EXIT_SUCCESS;
	const char* executable_path = (argc > 0 && argv != nullptr && argv[0] != nullptr) ? argv[0] : ".";

	if (!glfwInit()) {
		std::cerr << "Failed to initialize GLFW\n";
		return EXIT_FAILURE;
	}

	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
	glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);

	glfw_window = glfwCreateWindow(default_window_width, default_window_height,
	                               default_window_title, nullptr, nullptr);
	if (glfw_window == nullptr) {
		status = EXIT_FAILURE;
		goto err_null_window;
	}

	glfwSetFramebufferSizeCallback(glfw_window, [](GLFWwindow*, int width, int height){
		if (width == 0 || height == 0) {
			return;
		}

		graphics::internal::resize(width, height);
	});

	if (ImGui::CreateContext() == nullptr) {
		std::cerr << "Failed to create ImGUI context\n";
		status = EXIT_FAILURE;
		goto err_imgui_init;
	}

	if (!ImGui_ImplGlfw_InitForVulkan(glfw_window, true)) {
		std::cerr << "Failed to initialize ImGUI GLFW backend for Vulkan renderer\n";
		status = EXIT_FAILURE;
		goto err_imgui_glfw_init;
	}

	if (!graphics::internal::initialize(glfw_window)) {
		std::cerr << "Failed to initialize graphics\n";
		status = EXIT_FAILURE;
		goto err_graphics_init;
	}

	if (!application::initialize(executable_path)) {
		std::cerr << "Failed to initialize application\n";
		status = EXIT_FAILURE;
		goto err_application_init;
	}

	glfwShowWindow(glfw_window);
	glfwPollEvents();

	while (!glfwWindowShouldClose(glfw_window)) {
		int width = 0, height = 0;
		glfwGetFramebufferSize(glfw_window, &width, &height);
		while ((width == 0 || height == 0) && !glfwWindowShouldClose(glfw_window)) {
			glfwWaitEvents();
			glfwGetFramebufferSize(glfw_window, &width, &height);
		}

		if (glfwWindowShouldClose(glfw_window)) {
			break;
		}

		glfwPollEvents();
		ImGui_ImplVulkan_NewFrame();
		ImGui_ImplGlfw_NewFrame();

		ImGui::NewFrame();
		application::update();
		ImGui::Render();

		graphics::internal::FrameData fd = graphics::internal::prepare();
		if (fd.command_buffer == VK_NULL_HANDLE) {
			status = EXIT_FAILURE;
			break;
		}
		application::render(fd);
		if (!graphics::internal::submitAndPresent()) {
			status = EXIT_FAILURE;
			break;
		}
	}

err_application_init:
	application::shutdown();
err_graphics_init:
	graphics::internal::shutdown();
	ImGui_ImplGlfw_Shutdown();
err_imgui_glfw_init:
	ImGui::DestroyContext();
err_imgui_init:
	glfwDestroyWindow(glfw_window);
err_null_window:
	glfwTerminate();

	return status;
}
