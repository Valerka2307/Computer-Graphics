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
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;
layout(location = 0) out vec3 world_position;
layout(location = 1) flat out vec3 world_normal;
layout(location = 2) out vec2 uv;
layout(location = 3) out vec4 shadow_position;

void main() {
    vec4 position = model.transform * vec4(in_position, 1.0);
    world_position = position.xyz;
    world_normal = mat3(model.transform) * in_normal;
    uv = in_uv;
    shadow_position = scene.light_view_projection * position;
    gl_Position = scene.view_projection * position;
}
