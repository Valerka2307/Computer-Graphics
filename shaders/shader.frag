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

layout(location = 0) centroid in vec3 world_position;
layout(location = 1) flat in vec3 world_normal;
layout(location = 2) centroid in vec2 uv;
layout(location = 3) centroid in vec4 shadow_position;
layout(location = 0) out vec4 out_color;
layout(set = 0, binding = 2) uniform sampler2D albedo_atlas;
layout(set = 0, binding = 3) uniform sampler2DShadow shadow_texture;

float shadowVisibility() {
    vec3 projected = shadow_position.xyz / shadow_position.w;
    vec2 shadow_uv = projected.xy * 0.5 + 0.5;
    if (projected.z < 0.0 || projected.z >= 1.0 ||
        any(lessThan(shadow_uv, vec2(0.0))) || any(greaterThanEqual(shadow_uv, vec2(1.0)))) {
        return 1.0;
    }

    vec2 texel = 1.0 / vec2(textureSize(shadow_texture, 0));
    float visible = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            visible += textureLod(shadow_texture, vec3(shadow_uv + vec2(x, y) * texel, projected.z), 0.0);
        }
    }
    return visible / 9.0;
}

void main() {
    vec3 albedo = model.solid_albedo.a > 0.0 ? model.solid_albedo.rgb : texture(albedo_atlas, uv).rgb;
    vec3 normal = normalize(world_normal);
    vec3 to_light = scene.light_direction_intensity.xyz;
    vec3 to_camera = normalize(scene.camera_position.xyz - world_position);

    float diffuse = max(dot(normal, to_light), 0.0);
    float specular = 0.0;
    if (diffuse > 0.0) {
        vec3 halfway = to_light + to_camera;
        halfway *= inversesqrt(max(dot(halfway, halfway), 1e-6));
        specular = pow(max(dot(normal, halfway), 0.0), model.specular_color_shininess.w);
    }

    vec3 ambient = scene.ambient_color_intensity.rgb * scene.ambient_color_intensity.w * albedo;
    vec3 light = scene.light_color.rgb * scene.light_direction_intensity.w;
    vec3 direct = light * (diffuse * albedo + specular * model.specular_color_shininess.rgb);
    float visible = diffuse > 0.0 ? shadowVisibility() : 1.0;
    out_color = vec4(ambient + visible * direct, 1.0);
}
