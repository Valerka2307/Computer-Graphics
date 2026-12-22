#version 450 core

layout(std140, set = 0, binding = 0) uniform GlobalUniforms {
    mat4 view_projection;
    mat4 light_view_projection;
    vec4 camera_position;
    vec4 light_direction_intensity;
    vec4 light_color;
    vec4 ambient_color_intensity;
} scene;

layout(std140, set = 0, binding = 1) uniform ModelUniforms {
    mat4 transform;
    vec4 specular_color_shininess;
    vec4 solid_albedo;
} model;

layout(location = 0) in vec3 in_position;

void main() {
    gl_Position = scene.light_view_projection * model.transform * vec4(in_position, 1.0);
}
