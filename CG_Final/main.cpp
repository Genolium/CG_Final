#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define TINYOBJLOADER_IMPLEMENTATION
#include "tiny_obj_loader.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <map>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

constexpr int WINDOW_WIDTH = 1920;
constexpr int WINDOW_HEIGHT = 1080;
constexpr unsigned int SHADOW_WIDTH = 4096 * 2, SHADOW_HEIGHT = 4096 * 2;
const double AU = 1.496e11;
const double orbitalScale = 150.0 / AU;
const double baseTimeScale = 20;
const double SATELLITE_ORBIT_SCALE = 150.0;

struct Camera {
	float radius = 80.0f;
	float yaw = 0.0f;
	float pitch = 20.0f;
	glm::vec3 position{ 0.0f };
	glm::vec3 front{ 0.0f, 0.0f, -1.0f };
	glm::vec3 up{ 0.0f, 1.0f, 0.0f };
	glm::vec3 right{ 1.0f, 0.0f, 0.0f };
	glm::vec3 worldUp = glm::vec3(0.0f, 1.0f, 0.0f);
	glm::vec3 target = glm::vec3(0.0f, 0.0f, 0.0f);

	float freeMoveSpeed = 50.0f;
	float freeRotationSpeed = 0.1f;
	glm::vec3 freePosition{ 0.0f, 0.0f, 50.0f };
	glm::vec3 freeFront{ 0.0f, 0.0f, -1.0f };
	glm::vec3 freeUp{ 0.0f, 1.0f, 0.0f };
	glm::vec3 freeRight{ 1.0f, 0.0f, 0.0f };
	float freeYaw = -90.0f;
	float freePitch = 0.0f;
};

struct Mouse {
	bool isFirst = true;
	bool isDragging = false;
	double lastX = WINDOW_WIDTH / 2.0;
	double lastY = WINDOW_HEIGHT / 2.0;
	bool cursorDisabled = false;
};

struct Mesh {
	GLuint VAO = 0;
	GLuint VBO = 0;
	GLuint EBO = 0;
	unsigned int indexCount = 0;
	bool isValid = false;
};

struct CelestialBody {
	std::string name;
	glm::vec3 color;
	float visualScale;
	Mesh* mesh;
	bool isLightSource = false;
	double mass;
	double semiMajorAxis;
	double orbitalPeriod;
	glm::dvec3 position;
	double angle = 0.0;
	std::string texturePath;
	GLuint textureID = 0;
	CelestialBody* parent = nullptr;
	bool hasRings = false;
	std::string ringTexturePath;
	GLuint ringTextureID = 0;
	Mesh* ringMesh = nullptr;
	double eccentricity = 0.0;
	Mesh orbitMesh;
};

Camera camera;
Mouse mouse;
double timeScale = baseTimeScale;
double deltaTime = 0.0;
double lastFrame = 0.0;
bool showOrbits = true;
bool pauseSimulation = false;
int currentFocus = 0;
std::vector<CelestialBody> bodies;
bool freeCameraEnabled = false;

GLuint shipTextureID = 0;

enum FreeCamMode { FIRST_PERSON = 1, THIRD_PERSON = 3 };
int freeCamMode = THIRD_PERSON;

struct Ship {
	glm::vec3 pos{ 0.0f };
	glm::vec3 vel{ 0.0f };
	float yaw = -90.0f;
	float pitch = 0.0f;
	float roll = 0.0f;
	glm::vec3 angVel{ 0.0f };

	float forwardAccel = 10.0f;
	float lateralAccel = 12.0f;
	float brakingForce = 180.0f;
	float maxSpeed = 15.0f;
	float linearDampingIdle = 5.0f;

	float angAccel = 220.0f;
	float angDrag = 8.0f;
	float maxAngVel = 180.0f;

	float throttle = 0.0f;
} ship;

const char* sceneVertexShaderSource = R"(
#version 430 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;
out vec3 FragPos;
out vec3 Normal;
out vec2 TexCoord;
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
void main() {
    FragPos = vec3(model * vec4(aPos, 1.0));
    Normal = mat3(transpose(inverse(model))) * aNormal;
    TexCoord = aTexCoord;
    gl_Position = projection * view * model * vec4(aPos, 1.0);
}
)";
const char* sceneFragmentShaderSource = R"(
#version 430 core
out vec4 FragColor;

in vec3 FragPos;
in vec3 Normal;
in vec2 TexCoord;

uniform vec3 objectColor;
uniform vec3 lightPos;
uniform vec3 viewPos;

uniform samplerCube depthMap;
uniform sampler2D texture1;
uniform samplerCube skybox;

uniform float far_plane;
uniform bool isLightSource;
uniform bool useTexture;

uniform float lightRadius;

const int NUM_BLOCKER_SAMPLES = 16;
const int NUM_PCF_SAMPLES     = 32;

const vec2 poisson[16] = vec2[](
    vec2(-0.613392, 0.617481), vec2(0.170019, -0.040254),
    vec2(-0.299417, -0.792146), vec2(0.645680, -0.493210),
    vec2(-0.651784, -0.054536), vec2(0.421003, 0.457962),
    vec2(-0.140317, 0.922165), vec2(-0.470280, 0.167714),
    vec2(-0.269018, 0.513180), vec2(0.123807, 0.839925),
    vec2(0.335743, -0.711155), vec2(0.702352, 0.259945),
    vec2(0.254412, 0.228958), vec2(-0.190980, -0.231960),
    vec2(-0.720488, -0.681330), vec2(0.531724, -0.091740)
);

float hash13(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 19.19);
    return fract((p.x + p.y) * p.z);
}

void buildTBN(vec3 n, out vec3 t, out vec3 b) {
    vec3 up = abs(n.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
    t = normalize(cross(up, n));
    b = cross(n, t);
}

float sampleDepthCubeMeters(vec3 sampleDir) {
    float d = texture(depthMap, sampleDir).r;
    return d * far_plane;
}

float PCSSShadow_Point(vec3 fragPos, vec3 surfaceNormal) {
    vec3 V = fragPos - lightPos;
    float dReceiver = length(V);
    vec3 dir = V / max(dReceiver, 1e-6);

    float ndotl = clamp(dot(normalize(surfaceNormal), normalize(-dir)), 0.0, 1.0);
    float bias = mix(0.0005, 0.02, 1.0 - ndotl);  
    vec3 T, B; buildTBN(dir, T, B);

    float ang = 6.2831853 * hash13(FragPos);
    mat2 R = mat2(cos(ang), -sin(ang), sin(ang), cos(ang));

    float avgBlocker = 0.0;
    int blockerCount = 0;
    float searchRadiusWorld = lightRadius;

    for (int i = 0; i < NUM_BLOCKER_SAMPLES; ++i) {
        vec2 o = R * poisson[i];
        vec3 sampleDir = normalize(V + (T * o.x + B * o.y) * searchRadiusWorld);
        float dBlocker = sampleDepthCubeMeters(sampleDir);
        if (dBlocker + bias < dReceiver) { 
            avgBlocker += dBlocker;
            blockerCount++;
        }
    }

    if (blockerCount == 0) {
        return 0.0; 
    }

    avgBlocker /= float(blockerCount);

    float penumbraWorld = ((dReceiver - avgBlocker) / max(avgBlocker, 1e-4)) * lightRadius;
    
    penumbraWorld *= 5.0f;
    penumbraWorld = clamp(penumbraWorld, 0.0, lightRadius * 40.0);

    float occlusion = 0.0;
    int taps = NUM_PCF_SAMPLES;
    float scale = penumbraWorld / max(lightRadius, 1e-6); 
    for (int i = 0; i < taps; ++i) {
        vec2 o = R * poisson[i % 16] * scale;
        vec3 sampleDir = normalize(V + (T * o.x + B * o.y) * penumbraWorld);
        float dOcc = sampleDepthCubeMeters(sampleDir);
        occlusion += (dOcc + bias < dReceiver) ? 1.0 : 0.0;
    }
    float shadow = occlusion / float(taps);
    return shadow;
}

void main() {
    vec4 texColor = useTexture ? texture(texture1, TexCoord) : vec4(objectColor, 1.0);

    if (isLightSource) {
        FragColor = vec4(texColor.rgb * 2.0, texColor.a);
        return;
    }

    vec3 normal = normalize(Normal);
    vec3 lightDir = normalize(lightPos - FragPos);
    vec3 viewDir  = normalize(viewPos - FragPos);

    vec3 ambient = 0.25 * texColor.rgb + 0.1 * texture(skybox, normal).rgb * texColor.rgb;

    float diff = max(dot(normal, lightDir), 0.0);
    vec3 diffuse = diff * texColor.rgb;

    vec3 halfwayDir = normalize(lightDir + viewDir);
    float spec = pow(max(dot(normal, halfwayDir), 0.0), 32.0);
    vec3 specular = vec3(0.4) * spec;

    float shadow = PCSSShadow_Point(FragPos, normal);

    vec3 lighting = ambient + (1.0 - shadow) * (diffuse + specular);

    vec3 reflectDir = reflect(-viewDir, normal);
    vec3 envColor = texture(skybox, reflectDir).rgb;
    lighting += envColor * 0.1;

    FragColor = vec4(lighting, useTexture ? texColor.a : 1.0);
}
)";
const char* shadowVertexShaderSource = R"(
#version 430 core
layout (location = 0) in vec3 aPos;
uniform mat4 model;
void main() {
    gl_Position = model * vec4(aPos, 1.0);
}
)";
const char* shadowGeometryShaderSource = R"(
#version 430 core
layout (triangles) in;
layout (triangle_strip, max_vertices=18) out;
uniform mat4 shadowMatrices[6];
out vec4 FragPos;
void main() {
    for(int face = 0; face < 6; ++face) {
        gl_Layer = face;
        for(int i = 0; i < 3; ++i) {
            FragPos = gl_in[i].gl_Position;
            gl_Position = shadowMatrices[face] * FragPos;
            EmitVertex();
        }
        EndPrimitive();
    }
}
)";
const char* shadowFragmentShaderSource = R"(
#version 430 core
in vec4 FragPos;
uniform vec3 lightPos;
uniform float far_plane;
void main() {
    gl_FragDepth = length(FragPos.xyz - lightPos) / far_plane;
}
)";
const char* skyboxVertexShaderSource = R"(
#version 430 core
layout (location = 0) in vec3 aPos;
out vec3 TexCoords;
uniform mat4 projection;
uniform mat4 view;
void main() {
    TexCoords = aPos;
    vec4 pos = projection * view * vec4(aPos, 1.0);
    gl_Position = pos.xyww;
}
)";
const char* skyboxFragmentShaderSource = R"(
#version 430 core
out vec4 FragColor;
in vec3 TexCoords;
uniform samplerCube skybox;
void main() {
    FragColor = texture(skybox, TexCoords);
}
)";
const char* orbitVertexShaderSource = R"(
#version 430 core
layout (location = 0) in vec3 aPos;
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
void main() {
    gl_Position = projection * view * model * vec4(aPos, 1.0);
}
)";

const char* orbitFragmentShaderSource = R"(
#version 430 core
out vec4 FragColor;
uniform vec3 orbitColor;
uniform float alpha;
void main() {
    FragColor = vec4(orbitColor, alpha);
}
)";

GLuint compileShader(GLenum type, const char* source);
GLuint createShaderProgram(const char* vs, const char* fs, const char* gs = nullptr);
GLuint loadCubemap(std::vector<std::string> faces);
GLuint loadTexture(const std::string& path);
Mesh createSphereMesh(float radius, unsigned int sectorCount, unsigned int stackCount);
Mesh createOrbitMesh(double semiMajorAxis, unsigned int segments, double eccentricity);
Mesh loadObjModelToMesh(const std::string& filepath);
void deleteMesh(Mesh& mesh);
void updateCameraVectors();
void updateFreeCameraVectors();
void toggleCameraMode(GLFWwindow* window);
void renderOrbit(GLuint shader, const Mesh& orbitMesh, const glm::vec3& color, const glm::mat4& view, const glm::mat4& projection, const glm::mat4& model);
void processInput(GLFWwindow* window);
void key_callback(GLFWwindow* window, int key, int scancode, int action, int mods);
void mouse_button_callback(GLFWwindow* window, int button, int action, int mods);
void cursor_position_callback(GLFWwindow* window, double xpos, double ypos);
void scroll_callback(GLFWwindow* window, double xoffset, double yoffset);
void framebuffer_size_callback(GLFWwindow* window, int width, int height);

static Mesh loadObj(const std::string& filepath) { return loadObjModelToMesh(filepath); }

void key_callback(GLFWwindow* window, int key, int scancode, int action, int mods) {
	if (action != GLFW_PRESS) return;

	switch (key) {
	case GLFW_KEY_ESCAPE:
		if (freeCameraEnabled) {
			toggleCameraMode(window);
		}
		else {
			glfwSetWindowShouldClose(window, GLFW_TRUE);
		}
		break;
	case GLFW_KEY_SPACE:
		pauseSimulation = !pauseSimulation;
		break;
	case GLFW_KEY_O:
		showOrbits = !showOrbits;
		break;
	case GLFW_KEY_R:
		camera.radius = 80.0f; camera.yaw = 0.0f; camera.pitch = 20.0f;
		timeScale = baseTimeScale; currentFocus = 0;
		break;
	case GLFW_KEY_EQUAL: case GLFW_KEY_KP_ADD:
		timeScale *= 2.0;
		break;
	case GLFW_KEY_MINUS: case GLFW_KEY_KP_SUBTRACT:
		timeScale /= 2.0;
		break;
	case GLFW_KEY_LEFT:
		if (!bodies.empty()) {
			currentFocus = (currentFocus - 1 + (int)bodies.size()) % (int)bodies.size();
			std::cout << "Focused on: " << bodies[currentFocus].name << std::endl;
		}
		break;
	case GLFW_KEY_RIGHT:
		if (!bodies.empty()) {
			currentFocus = (currentFocus + 1) % (int)bodies.size();
			std::cout << "Focused on: " << bodies[currentFocus].name << std::endl;
		}
		break;
	case GLFW_KEY_C:
		toggleCameraMode(window);
		if (freeCameraEnabled) freeCamMode = THIRD_PERSON;
		break;
	case GLFW_KEY_V:
		if (freeCameraEnabled) {
			freeCamMode = (freeCamMode == FIRST_PERSON) ? THIRD_PERSON : FIRST_PERSON;
			std::cout << "Free camera mode set to: " << (freeCamMode == FIRST_PERSON ? "1st-person" : "3rd-person ship") << std::endl;
			updateFreeCameraVectors();
		}
		break;
	}
}

int main() {
	if (!glfwInit()) {
		std::cerr << "Failed to initialize GLFW" << std::endl;
		return -1;
	}

	glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
	glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
	glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
	glfwWindowHint(GLFW_SAMPLES, 4);
	glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);

	GLFWwindow* window = glfwCreateWindow(WINDOW_WIDTH, WINDOW_HEIGHT, "Solar System Simulation", nullptr, nullptr);
	if (!window) {
		std::cerr << "Failed to create GLFW window" << std::endl;
		glfwTerminate();
		return -1;
	}

	glfwMakeContextCurrent(window);
	glfwSwapInterval(1);

	glewExperimental = GL_TRUE;
	GLenum glewErr = glewInit();
	if (glewErr != GLEW_OK) {
		std::cerr << "Failed to initialize GLEW: " << glewGetErrorString(glewErr) << std::endl;
		glfwTerminate();
		return -1;
	}
	glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);

	while (glGetError() != GL_NO_ERROR) {}

	std::cout << "--- CONTROLS ---\n";
	std::cout << "Mouse Drag (Left) : Rotate orbital camera\n";
	std::cout << "Mouse Scroll      : Zoom in/out\n";
	std::cout << "+/-               : Increase/Decrease simulation speed\n";
	std::cout << "SPACE             : Pause/Resume simulation\n";
	std::cout << "O                 : Toggle orbit visibility\n";
	std::cout << "R                 : Reset camera & speed\n";
	std::cout << "Arrow Left/Right  : Cycle focus through celestial bodies\n";
	std::cout << "C                 : Toggle Free Camera / Orbital Camera\n";
	std::cout << "V                 : Toggle Free Camera View (1st/3rd person)\n";
	std::cout << "--- Free Camera ---\n";
	std::cout << "WASD QE           : Move camera\n";
	std::cout << "Shift             : Move faster\n";
	std::cout << "ESC               : Exit Free Cam, then exit application\n\n";

	glfwSetKeyCallback(window, key_callback);
	glfwSetMouseButtonCallback(window, mouse_button_callback);
	glfwSetCursorPosCallback(window, cursor_position_callback);
	glfwSetScrollCallback(window, scroll_callback);
	glfwSetFramebufferSizeCallback(window, framebuffer_size_callback);

	glEnable(GL_DEPTH_TEST);
	glEnable(GL_CULL_FACE);
	glEnable(GL_MULTISAMPLE);
	glCullFace(GL_BACK);

	GLuint sceneShader = createShaderProgram(sceneVertexShaderSource, sceneFragmentShaderSource);
	GLuint shadowShader = createShaderProgram(shadowVertexShaderSource, shadowFragmentShaderSource, shadowGeometryShaderSource);
	GLuint skyboxShader = createShaderProgram(skyboxVertexShaderSource, skyboxFragmentShaderSource);
	GLuint orbitShader = createShaderProgram(orbitVertexShaderSource, orbitFragmentShaderSource);

	float skyboxVertices[] = {
		-1.0f,  1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f,  1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f,
		-1.0f, -1.0f,  1.0f, -1.0f, -1.0f, -1.0f, -1.0f,  1.0f, -1.0f, -1.0f,  1.0f, -1.0f, -1.0f,  1.0f,  1.0f, -1.0f, -1.0f,  1.0f,
		 1.0f, -1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,  1.0f,  1.0f, 1.0f,  1.0f,  1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f,
		-1.0f, -1.0f,  1.0f, -1.0f,  1.0f,  1.0f,  1.0f,  1.0f,  1.0f, 1.0f,  1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f, -1.0f,  1.0f,
		-1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f,  1.0f, 1.0f,  1.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f, -1.0f,
		-1.0f, -1.0f, -1.0f, -1.0f, -1.0f,  1.0f,  1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f,  1.0f,  1.0f, -1.0f,  1.0f
	};

	GLuint skyboxVAO, skyboxVBO;
	glGenVertexArrays(1, &skyboxVAO);
	glGenBuffers(1, &skyboxVBO);
	glBindVertexArray(skyboxVAO);
	glBindBuffer(GL_ARRAY_BUFFER, skyboxVBO);
	glBufferData(GL_ARRAY_BUFFER, sizeof(skyboxVertices), skyboxVertices, GL_STATIC_DRAW);
	glEnableVertexAttribArray(0);
	glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);

	std::map<std::string, Mesh> models;
	models["sphere"] = createSphereMesh(1.0f, 64, 32);

	models["mercury"] = loadObj("models/mercury.obj");
	if (!models["mercury"].isValid) models["mercury"] = models["sphere"];

	models["venus"] = loadObj("models/venus.obj");
	if (!models["venus"].isValid) models["venus"] = models["sphere"];

	models["earth"] = loadObj("models/earth.obj");
	if (!models["earth"].isValid) models["earth"] = models["sphere"];

	models["mars"] = loadObj("models/mars.obj");
	if (!models["mars"].isValid) models["mars"] = models["sphere"];

	models["jupiter"] = loadObj("models/jupiter.obj");
	if (!models["jupiter"].isValid) models["jupiter"] = models["sphere"];

	models["saturn"] = loadObj("models/saturn.obj");
	if (!models["saturn"].isValid) models["saturn"] = models["sphere"];

	models["saturn_rings"] = loadObj("models/saturn_rings.obj");

	models["uranus"] = loadObj("models/uranus.obj");
	if (!models["uranus"].isValid) models["uranus"] = models["sphere"];

	models["neptune"] = loadObj("models/neptune.obj");
	if (!models["neptune"].isValid) models["neptune"] = models["sphere"];

	models["iss"] = loadObj("models/iss.obj");
	if (!models["iss"].isValid) models["iss"] = models["sphere"];

	models["ship"] = loadObj("models/ship.obj");
	if (!models["ship"].isValid) models["ship"] = models["sphere"];
	shipTextureID = loadTexture("textures/ship.png");

	std::vector<std::string> faces = {
		"textures/right.jpg", "textures/left.jpg",
		"textures/top.jpg", "textures/bottom.jpg",
		"textures/front.jpg", "textures/back.jpg"
	};
	GLuint cubemapTexture = loadCubemap(faces);

	GLuint depthMapFBO, depthCubemap;
	glGenFramebuffers(1, &depthMapFBO);
	glGenTextures(1, &depthCubemap);
	glBindTexture(GL_TEXTURE_CUBE_MAP, depthCubemap);
	for (unsigned int i = 0; i < 6; ++i) {
		glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, GL_DEPTH_COMPONENT32F,
			SHADOW_WIDTH, SHADOW_HEIGHT, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
	}
	glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
	glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);

	glBindFramebuffer(GL_FRAMEBUFFER, depthMapFBO);
	glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, depthCubemap, 0);
	glDrawBuffer(GL_NONE);
	glReadBuffer(GL_NONE);
	glBindFramebuffer(GL_FRAMEBUFFER, 0);

	bodies.emplace_back(CelestialBody{ "Sun", {1.0f, 0.95f, 0.3f}, 8.0f, &models["sphere"], true, 1.989e30, 0.0, 0.0, {0,0,0}, 0.0, "textures/sun.jpg", 0, nullptr, false, "", 0, nullptr, 0.0 });
	bodies.emplace_back(CelestialBody{ "Mercury", {0.7f, 0.7f, 0.7f}, 0.4f, &models["mercury"], false, 3.285e23, 0.387 * AU, 87.97, {0,0,0}, 0.0, "textures/mercury.jpg", 0, nullptr, false, "", 0, nullptr, 0.2056 });
	bodies.emplace_back(CelestialBody{ "Venus", {0.9f, 0.7f, 0.4f}, 0.9f, &models["venus"], false, 4.867e24, 0.723 * AU, 224.7, {0,0,0}, 0.0, "textures/venus.jpg", 0, nullptr, false, "", 0, nullptr, 0.0068 });
	bodies.emplace_back(CelestialBody{ "Earth", {0.2f, 0.4f, 0.9f}, 1.0f, &models["earth"], false, 5.972e24, 1.000 * AU, 365.25, {0,0,0}, 0.0, "textures/earth.jpg", 0, nullptr, false, "", 0, nullptr, 0.0167 });
	bodies.emplace_back(CelestialBody{ "Mars", {0.9f, 0.3f, 0.1f}, 0.5f, &models["mars"], false, 6.39e23, 1.524 * AU, 687.0, {0,0,0}, 0.0, "textures/mars.jpg", 0, nullptr, false, "", 0, nullptr, 0.0934 });
	bodies.emplace_back(CelestialBody{ "Jupiter", {0.8f, 0.7f, 0.5f}, 11.0f, &models["jupiter"], false, 1.898e27, 5.203 * AU, 4332.8, {0,0,0}, 0.0, "textures/jupiter.jpg", 0, nullptr, false, "", 0, nullptr, 0.0484 });
	bodies.emplace_back(CelestialBody{ "Saturn", {0.9f, 0.8f, 0.6f}, 9.5f, &models["saturn"], false, 5.683e26, 9.537 * AU, 10759.2, {0,0,0}, 0.0, "textures/saturn.jpg", 0, nullptr, true, "textures/saturn_rings.png", 0, &models["saturn_rings"], 0.0542 });
	bodies.emplace_back(CelestialBody{ "Uranus", {0.5f, 0.8f, 0.9f}, 4.0f, &models["uranus"], false, 8.681e25, 19.191 * AU, 30687.2, {0,0,0}, 0.0, "textures/uranus.jpg", 0, nullptr, false, "", 0, nullptr, 0.0472 });
	bodies.emplace_back(CelestialBody{ "Neptune", {0.2f, 0.3f, 0.9f}, 3.9f, &models["neptune"], false, 1.024e26, 30.069 * AU, 60190.0, {0,0,0}, 0.0, "textures/neptune.jpg", 0, nullptr, false, "", 0, nullptr, 0.0086 });
	bodies.emplace_back(CelestialBody{ "Moon", {0.5f, 0.5f, 0.5f}, 0.27f, &models["sphere"], false, 7.342e22, 4.712e7, 27.3, {0,0,0}, 0.0, "textures/moon.jpg", 0, nullptr, false, "", 0, nullptr, 0.0549 });
	bodies.emplace_back(CelestialBody{ "ISS", {0.8f, 0.8f, 0.8f}, 0.001f, &models["iss"], false, 4.2e5, 1.356e7, 0.064, {0,0,0}, 0.0, "textures/iss.jpg", 0, nullptr, false, "", 0, nullptr, 0.0003 });

	bodies[0].position = glm::dvec3(0.0);

	bodies.emplace_back(CelestialBody{ "Titan", {0.7f, 0.6f, 0.5f}, 0.4f, &models["sphere"], false, 1.3452e23, 1.221e9, 15.945, {0,0,0}, 0.0, "textures/phobos.jpg", 0, nullptr, false, "", 0, nullptr, 0.0288 });
	bodies.emplace_back(CelestialBody{ "Phobos", {0.6f, 0.6f, 0.6f}, 0.06f, &models["sphere"], false, 1.0659e16, 9.378e6, 0.319, {0,0,0}, 0.0, "textures/phobos.jpg", 0, nullptr, false, "", 0, nullptr, 0.0151 });
	bodies.emplace_back(CelestialBody{ "Deimos", {0.7f, 0.7f, 0.7f}, 0.05f, &models["sphere"], false, 1.4762e15, 2.345e7, 1.263, {0,0,0}, 0.0, "textures/phobos.jpg", 0, nullptr, false, "", 0, nullptr, 0.0002 });

	for (size_t i = 0; i < bodies.size(); ++i) {
		if (bodies[i].name == "Titan") {
			for (size_t j = 0; j < bodies.size(); ++j) if (bodies[j].name == "Saturn") { bodies[i].parent = &bodies[j]; break; }
		}
		else if (bodies[i].name == "Phobos" || bodies[i].name == "Deimos") {
			for (size_t j = 0; j < bodies.size(); ++j) if (bodies[j].name == "Mars") { bodies[i].parent = &bodies[j]; break; }
		}
		else if (bodies[i].name == "Moon" || bodies[i].name == "ISS") {
			for (size_t j = 0; j < bodies.size(); ++j) if (bodies[j].name == "Earth") { bodies[i].parent = &bodies[j]; break; }
		}
	}

	for (auto& body : bodies) {
		if (!body.texturePath.empty()) body.textureID = loadTexture(body.texturePath);
		if (body.hasRings && !body.ringTexturePath.empty()) body.ringTextureID = loadTexture(body.ringTexturePath);
		if (body.semiMajorAxis > 0) {
			double scaledAxis = body.parent ? body.semiMajorAxis * SATELLITE_ORBIT_SCALE : body.semiMajorAxis;
			body.orbitMesh = createOrbitMesh(scaledAxis, 200, body.eccentricity);
		}
	}

	int earthIndex = -1;
	for (size_t i = 0; i < bodies.size(); ++i) if (bodies[i].name == "Earth") { earthIndex = (int)i; break; }
	if (earthIndex >= 0) {
		ship.pos = glm::vec3(bodies[earthIndex].position * orbitalScale) + glm::vec3(0.0f, 5.0f, 30.0f);
		ship.vel = glm::vec3(0.0f);
		ship.yaw = -90.0f; ship.pitch = 0.0f;
	}

	updateFreeCameraVectors();
	updateCameraVectors();

	const double SUN_RADIUS_M = 6.9634e8;
	float lightRadiusWorld = (float)(orbitalScale * SUN_RADIUS_M);

	glUseProgram(sceneShader);
	glUniform1i(glGetUniformLocation(sceneShader, "depthMap"), 0);
	glUniform1i(glGetUniformLocation(sceneShader, "texture1"), 1);
	glUniform1i(glGetUniformLocation(sceneShader, "skybox"), 2);
	glUniform1f(glGetUniformLocation(sceneShader, "lightRadius"), lightRadiusWorld);

	glUseProgram(skyboxShader);
	glUniform1i(glGetUniformLocation(skyboxShader, "skybox"), 2);

	while (!glfwWindowShouldClose(window)) {
		double currentFrame = glfwGetTime();
		deltaTime = currentFrame - lastFrame;
		lastFrame = currentFrame;

		processInput(window);

		if (!pauseSimulation) {
			for (auto& body : bodies) {
				if (body.orbitalPeriod > 0) {
					double timeInDays = deltaTime * (timeScale / baseTimeScale);
					body.angle += (2.0 * M_PI / body.orbitalPeriod) * timeInDays;
					if (body.angle > 2.0 * M_PI) body.angle -= 2.0 * M_PI;

					glm::dvec3 parentPos = body.parent ? body.parent->position : glm::dvec3(0.0);
					double scaledAxis = body.parent ? body.semiMajorAxis * SATELLITE_ORBIT_SCALE : body.semiMajorAxis;
					double r = scaledAxis * (1.0 - body.eccentricity * body.eccentricity) / (1.0 + body.eccentricity * cos(body.angle));

					body.position.x = parentPos.x + r * cos(body.angle);
					body.position.z = parentPos.z + r * sin(body.angle);
					body.position.y = parentPos.y;
				}
			}
		}

		updateCameraVectors();
		updateFreeCameraVectors();
		const glm::vec3 lightPos = glm::vec3(bodies[0].position * orbitalScale);

		const float far_plane = 6000.0f;
		glm::mat4 shadowProj = glm::perspective(glm::radians(90.0f), (float)SHADOW_WIDTH / (float)SHADOW_HEIGHT, 10.0f, far_plane);
		std::vector<glm::mat4> shadowTransforms = {
			shadowProj * glm::lookAt(lightPos, lightPos + glm::vec3(1.0, 0.0, 0.0), glm::vec3(0.0, -1.0, 0.0)),
			shadowProj * glm::lookAt(lightPos, lightPos + glm::vec3(-1.0, 0.0, 0.0), glm::vec3(0.0, -1.0, 0.0)),
			shadowProj * glm::lookAt(lightPos, lightPos + glm::vec3(0.0, 1.0, 0.0), glm::vec3(0.0, 0.0, 1.0)),
			shadowProj * glm::lookAt(lightPos, lightPos + glm::vec3(0.0, -1.0, 0.0), glm::vec3(0.0, 0.0, -1.0)),
			shadowProj * glm::lookAt(lightPos, lightPos + glm::vec3(0.0, 0.0, 1.0), glm::vec3(0.0, -1.0, 0.0)),
			shadowProj * glm::lookAt(lightPos, lightPos + glm::vec3(0.0, 0.0, -1.0), glm::vec3(0.0, -1.0, 0.0))
		};

		glViewport(0, 0, SHADOW_WIDTH, SHADOW_HEIGHT);
		glBindFramebuffer(GL_FRAMEBUFFER, depthMapFBO);
		glClear(GL_DEPTH_BUFFER_BIT);
		glUseProgram(shadowShader);

		glCullFace(GL_FRONT);

		for (unsigned int i = 0; i < 6; ++i)
			glUniformMatrix4fv(glGetUniformLocation(shadowShader, ("shadowMatrices[" + std::to_string(i) + "]").c_str()), 1, GL_FALSE, glm::value_ptr(shadowTransforms[i]));
		glUniform3fv(glGetUniformLocation(shadowShader, "lightPos"), 1, glm::value_ptr(lightPos));
		glUniform1f(glGetUniformLocation(shadowShader, "far_plane"), far_plane);

		for (const auto& body : bodies) {
			if (!body.mesh->isValid) continue;
			if (body.isLightSource) continue;

			glm::mat4 model = glm::translate(glm::mat4(1.0f), glm::vec3(body.position * orbitalScale));
			model = glm::scale(model, glm::vec3(body.visualScale));
			glUniformMatrix4fv(glGetUniformLocation(shadowShader, "model"), 1, GL_FALSE, glm::value_ptr(model));
			glBindVertexArray(body.mesh->VAO);
			glDrawElements(GL_TRIANGLES, body.mesh->indexCount, GL_UNSIGNED_INT, 0);
		}

		glBindFramebuffer(GL_FRAMEBUFFER, 0);

		glCullFace(GL_BACK);

		glViewport(0, 0, WINDOW_WIDTH, WINDOW_HEIGHT);
		glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

		glm::mat4 projection = glm::perspective(glm::radians(60.0f), (float)WINDOW_WIDTH / (float)WINDOW_HEIGHT, 0.1f, 5000.0f);
		glm::mat4 view = freeCameraEnabled ?
			glm::lookAt(camera.freePosition, camera.freePosition + camera.freeFront, camera.freeUp) :
			glm::lookAt(camera.position, camera.target, camera.up);

		glUseProgram(sceneShader);
		glUniform1f(glGetUniformLocation(sceneShader, "lightRadius"), lightRadiusWorld);
		glUniformMatrix4fv(glGetUniformLocation(sceneShader, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
		glUniformMatrix4fv(glGetUniformLocation(sceneShader, "view"), 1, GL_FALSE, glm::value_ptr(view));
		glUniform3fv(glGetUniformLocation(sceneShader, "viewPos"), 1, glm::value_ptr(freeCameraEnabled ? camera.freePosition : camera.position));
		glUniform3fv(glGetUniformLocation(sceneShader, "lightPos"), 1, glm::value_ptr(lightPos));
		glUniform1f(glGetUniformLocation(sceneShader, "far_plane"), far_plane);

		glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_CUBE_MAP, depthCubemap);
		glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_CUBE_MAP, cubemapTexture);

		for (const auto& body : bodies) {
			if (!body.mesh->isValid) continue;
			glm::mat4 model = glm::translate(glm::mat4(1.0f), glm::vec3(body.position * orbitalScale));
			model = glm::rotate(model, (float)body.angle * 0.5f, glm::vec3(0.0f, 1.0f, 0.0f));
			model = glm::scale(model, glm::vec3(body.visualScale));

			glUniformMatrix4fv(glGetUniformLocation(sceneShader, "model"), 1, GL_FALSE, glm::value_ptr(model));
			glUniform3fv(glGetUniformLocation(sceneShader, "objectColor"), 1, glm::value_ptr(body.color));
			glUniform1i(glGetUniformLocation(sceneShader, "isLightSource"), body.isLightSource);
			glUniform1i(glGetUniformLocation(sceneShader, "useTexture"), body.textureID != 0);

			glActiveTexture(GL_TEXTURE1);
			glBindTexture(GL_TEXTURE_2D, body.textureID);
			glBindVertexArray(body.mesh->VAO);
			glDrawElements(GL_TRIANGLES, body.mesh->indexCount, GL_UNSIGNED_INT, 0);

			if (body.hasRings && body.ringMesh && body.ringMesh->isValid) {
				glEnable(GL_BLEND);
				glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
				glCullFace(GL_NONE);
				glUniform1i(glGetUniformLocation(sceneShader, "isLightSource"), 0);
				glUniform1i(glGetUniformLocation(sceneShader, "useTexture"), body.ringTextureID != 0);

				glm::mat4 ringModel = glm::translate(glm::mat4(1.0f), glm::vec3(body.position * orbitalScale));
				ringModel = glm::rotate(ringModel, glm::radians(26.7f), glm::vec3(1.0, 0.0, 0.3));
				ringModel = glm::scale(ringModel, glm::vec3(body.visualScale * 2.0f));
				glUniformMatrix4fv(glGetUniformLocation(sceneShader, "model"), 1, GL_FALSE, glm::value_ptr(ringModel));

				glBindTexture(GL_TEXTURE_2D, body.ringTextureID);
				glBindVertexArray(body.ringMesh->VAO);
				glDrawElements(GL_TRIANGLES, body.ringMesh->indexCount, GL_UNSIGNED_INT, 0);

				glCullFace(GL_BACK);
				glDisable(GL_BLEND);
			}
		}

		if (models.find("ship") != models.end() && models["ship"].isValid) {
			Mesh& shipMesh = models["ship"];
			glm::mat4 shipModel = glm::translate(glm::mat4(1.0f), ship.pos);
			shipModel = glm::rotate(shipModel, glm::radians(ship.yaw), glm::vec3(0.0f, 1.0f, 0.0f));
			shipModel = glm::rotate(shipModel, glm::radians(ship.pitch), glm::vec3(1.0f, 0.0f, 0.0f));
			shipModel = glm::rotate(shipModel, glm::radians(ship.roll), glm::vec3(0.0f, 0.0f, 1.0f));
			shipModel = glm::scale(shipModel, glm::vec3(0.05f));

			glUniformMatrix4fv(glGetUniformLocation(sceneShader, "model"), 1, GL_FALSE, glm::value_ptr(shipModel));
			glUniform3fv(glGetUniformLocation(sceneShader, "objectColor"), 1, glm::value_ptr(glm::vec3(0.8f)));
			glUniform1i(glGetUniformLocation(sceneShader, "isLightSource"), 0);
			glUniform1i(glGetUniformLocation(sceneShader, "useTexture"), shipTextureID != 0);

			if (shipTextureID != 0) {
				glActiveTexture(GL_TEXTURE1);
				glBindTexture(GL_TEXTURE_2D, shipTextureID);
			}

			glBindVertexArray(shipMesh.VAO);
			glDrawElements(GL_TRIANGLES, shipMesh.indexCount, GL_UNSIGNED_INT, 0);
			glBindVertexArray(0);
		}

		if (showOrbits) {
			for (const auto& body : bodies) {
				if (body.orbitMesh.isValid) {
					glm::mat4 model = body.parent ? glm::translate(glm::mat4(1.0f), glm::vec3(body.parent->position * orbitalScale)) : glm::mat4(1.0f);
					renderOrbit(orbitShader, body.orbitMesh, body.color, view, projection, model);
				}
			}
		}

		glDepthFunc(GL_LEQUAL);
		glUseProgram(skyboxShader);
		glUniformMatrix4fv(glGetUniformLocation(skyboxShader, "view"), 1, GL_FALSE, glm::value_ptr(glm::mat4(glm::mat3(view))));
		glUniformMatrix4fv(glGetUniformLocation(skyboxShader, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
		glBindVertexArray(skyboxVAO);
		glActiveTexture(GL_TEXTURE2);
		glBindTexture(GL_TEXTURE_CUBE_MAP, cubemapTexture);
		glDrawArrays(GL_TRIANGLES, 0, 36);
		glDepthFunc(GL_LESS);

		glfwSwapBuffers(window);
		glfwPollEvents();
	}

	glDeleteVertexArrays(1, &skyboxVAO);
	glDeleteBuffers(1, &skyboxVBO);
	for (auto& pair : models) deleteMesh(pair.second);
	for (auto& body : bodies) {
		if (body.textureID != 0) glDeleteTextures(1, &body.textureID);
		if (body.ringTextureID != 0) glDeleteTextures(1, &body.ringTextureID);
		deleteMesh(body.orbitMesh);
	}
	glDeleteFramebuffers(1, &depthMapFBO);
	glDeleteTextures(1, &depthCubemap);
	glDeleteTextures(1, &cubemapTexture);
	glDeleteProgram(sceneShader);
	glDeleteProgram(shadowShader);
	glDeleteProgram(skyboxShader);
	glDeleteProgram(orbitShader);

	glfwTerminate();
	return 0;
}

GLuint compileShader(GLenum type, const char* source) {
	GLuint shader = glCreateShader(type);
	glShaderSource(shader, 1, &source, NULL);
	glCompileShader(shader);
	int success;
	char infoLog[512];
	glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
	if (!success) {
		glGetShaderInfoLog(shader, 512, NULL, infoLog);
		std::cerr << "ERROR::SHADER::COMPILATION_FAILED\n" << infoLog << std::endl;
	}
	return shader;
}

GLuint createShaderProgram(const char* vs, const char* fs, const char* gs) {
	GLuint vertexShader = compileShader(GL_VERTEX_SHADER, vs);
	GLuint fragmentShader = compileShader(GL_FRAGMENT_SHADER, fs);
	GLuint geometryShader = 0;
	if (gs) {
		geometryShader = compileShader(GL_GEOMETRY_SHADER, gs);
	}
	GLuint program = glCreateProgram();
	glAttachShader(program, vertexShader);
	glAttachShader(program, fragmentShader);
	if (gs) {
		glAttachShader(program, geometryShader);
	}
	glLinkProgram(program);
	int success;
	char infoLog[512];
	glGetProgramiv(program, GL_LINK_STATUS, &success);
	if (!success) {
		glGetProgramInfoLog(program, 512, NULL, infoLog);
		std::cerr << "ERROR::PROGRAM::LINKING_FAILED\n" << infoLog << std::endl;
	}
	glDeleteShader(vertexShader);
	glDeleteShader(fragmentShader);
	if (gs) {
		glDeleteShader(geometryShader);
	}
	return program;
}

GLuint loadTexture(const std::string& path) {
	GLuint textureID;
	glGenTextures(1, &textureID);
	int width, height, nrComponents;
	unsigned char* data = stbi_load(path.c_str(), &width, &height, &nrComponents, 0);
	if (data) {
		GLenum format;
		if (nrComponents == 1) format = GL_RED;
		else if (nrComponents == 3) format = GL_RGB;
		else format = GL_RGBA;

		glBindTexture(GL_TEXTURE_2D, textureID);
		glTexImage2D(GL_TEXTURE_2D, 0, format, width, height, 0, format, GL_UNSIGNED_BYTE, data);
		glGenerateMipmap(GL_TEXTURE_2D);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
		glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
		stbi_image_free(data);
		std::cout << "Loaded texture: " << path << std::endl;
	}
	else {
		std::cerr << "Failed to load texture: " << path << std::endl;
		glDeleteTextures(1, &textureID);
		textureID = 0;
	}
	return textureID;
}

Mesh createSphereMesh(float radius, unsigned int sectorCount, unsigned int stackCount) {
	Mesh mesh;
	std::vector<float> vertices;
	std::vector<unsigned int> indices;

	for (unsigned int i = 0; i <= stackCount; ++i) {
		float stackAngle = M_PI / 2 - i * (M_PI / stackCount);
		float xy = radius * cosf(stackAngle);
		float z = radius * sinf(stackAngle);
		for (unsigned int j = 0; j <= sectorCount; ++j) {
			float sectorAngle = j * (2 * M_PI / sectorCount);
			vertices.push_back(xy * cosf(sectorAngle));
			vertices.push_back(xy * sinf(sectorAngle));
			vertices.push_back(z);
			vertices.push_back(cosf(stackAngle) * cosf(sectorAngle));
			vertices.push_back(cosf(stackAngle) * sinf(sectorAngle));
			vertices.push_back(sinf(stackAngle));
			vertices.push_back((float)j / sectorCount);
			vertices.push_back((float)i / stackCount);
		}
	}

	for (unsigned int i = 0; i < stackCount; ++i) {
		unsigned int k1 = i * (sectorCount + 1);
		unsigned int k2 = k1 + sectorCount + 1;
		for (unsigned int j = 0; j < sectorCount; ++j, ++k1, ++k2) {
			if (i != 0) {
				indices.push_back(k1);
				indices.push_back(k2);
				indices.push_back(k1 + 1);
			}
			if (i != (stackCount - 1)) {
				indices.push_back(k1 + 1);
				indices.push_back(k2);
				indices.push_back(k2 + 1);
			}
		}
	}

	glGenVertexArrays(1, &mesh.VAO);
	glBindVertexArray(mesh.VAO);
	glGenBuffers(1, &mesh.VBO);
	glBindBuffer(GL_ARRAY_BUFFER, mesh.VBO);
	glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_STATIC_DRAW);
	glGenBuffers(1, &mesh.EBO);
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh.EBO);
	glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(unsigned int), indices.data(), GL_STATIC_DRAW);

	GLsizei stride = 8 * sizeof(float);
	glEnableVertexAttribArray(0);
	glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)0);
	glEnableVertexAttribArray(1);
	glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)(3 * sizeof(float)));
	glEnableVertexAttribArray(2);
	glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, (void*)(6 * sizeof(float)));

	glBindVertexArray(0);
	mesh.indexCount = indices.size();
	mesh.isValid = true;
	return mesh;
}

Mesh createOrbitMesh(double semiMajorAxis, unsigned int segments, double eccentricity) {
	Mesh mesh;
	std::vector<glm::vec3> vertices;
	double b = semiMajorAxis * std::sqrt(1.0 - eccentricity * eccentricity);
	double focus_offset = semiMajorAxis * eccentricity;

	for (unsigned int i = 0; i <= segments; ++i) {
		float angle = (float)i / (float)segments * 2.0f * M_PI;
		float x = (float)(semiMajorAxis * cos(angle) - focus_offset);
		float z = (float)(b * sin(angle));
		vertices.emplace_back(x * orbitalScale, 0.0f, z * orbitalScale);
	}

	glGenVertexArrays(1, &mesh.VAO);
	glGenBuffers(1, &mesh.VBO);
	glBindVertexArray(mesh.VAO);
	glBindBuffer(GL_ARRAY_BUFFER, mesh.VBO);
	glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(glm::vec3), vertices.data(), GL_STATIC_DRAW);
	glEnableVertexAttribArray(0);
	glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(glm::vec3), (void*)0);

	glBindVertexArray(0);
	mesh.indexCount = vertices.size();
	mesh.isValid = true;
	return mesh;
}

Mesh loadObjModelToMesh(const std::string& filepath) {
	Mesh mesh;
	tinyobj::attrib_t attrib;
	std::vector<tinyobj::shape_t> shapes;
	std::vector<tinyobj::material_t> materials;
	std::string warn, err;

	if (!tinyobj::LoadObj(&attrib, &shapes, &materials, &warn, &err, filepath.c_str())) {
		std::cerr << "TINYOBJLOADER: " << warn << err << std::endl;
		return mesh;
	}

	std::vector<float> packed_vertices;
	std::vector<unsigned int> indices;
	std::map<std::tuple<int, int, int>, unsigned int> vertex_map;

	for (const auto& shape : shapes) {
		for (const auto& index : shape.mesh.indices) {
			std::tuple<int, int, int> v_indices = { index.vertex_index, index.normal_index, index.texcoord_index };

			if (vertex_map.find(v_indices) == vertex_map.end()) {
				vertex_map[v_indices] = packed_vertices.size() / 8;

				packed_vertices.push_back(attrib.vertices[3 * index.vertex_index + 0]);
				packed_vertices.push_back(attrib.vertices[3 * index.vertex_index + 1]);
				packed_vertices.push_back(attrib.vertices[3 * index.vertex_index + 2]);

				if (index.normal_index >= 0) {
					packed_vertices.push_back(attrib.normals[3 * index.normal_index + 0]);
					packed_vertices.push_back(attrib.normals[3 * index.normal_index + 1]);
					packed_vertices.push_back(attrib.normals[3 * index.normal_index + 2]);
				}
				else {
					packed_vertices.push_back(0); packed_vertices.push_back(1); packed_vertices.push_back(0);
				}

				if (index.texcoord_index >= 0) {
					packed_vertices.push_back(attrib.texcoords[2 * index.texcoord_index + 0]);
					packed_vertices.push_back(1.0f - attrib.texcoords[2 * index.texcoord_index + 1]);
				}
				else {
					packed_vertices.push_back(0); packed_vertices.push_back(0);
				}
			}
			indices.push_back(vertex_map[v_indices]);
		}
	}

	glGenVertexArrays(1, &mesh.VAO);
	glBindVertexArray(mesh.VAO);
	glGenBuffers(1, &mesh.VBO);
	glBindBuffer(GL_ARRAY_BUFFER, mesh.VBO);
	glBufferData(GL_ARRAY_BUFFER, packed_vertices.size() * sizeof(float), packed_vertices.data(), GL_STATIC_DRAW);
	glGenBuffers(1, &mesh.EBO);
	glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, mesh.EBO);
	glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(unsigned int), indices.data(), GL_STATIC_DRAW);

	GLsizei stride = 8 * sizeof(float);
	glEnableVertexAttribArray(0);
	glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)0);
	glEnableVertexAttribArray(1);
	glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)(3 * sizeof(float)));
	glEnableVertexAttribArray(2);
	glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, (void*)(6 * sizeof(float)));

	glBindVertexArray(0);
	mesh.indexCount = indices.size();
	mesh.isValid = true;
	return mesh;
}

void deleteMesh(Mesh& mesh) {
	if (mesh.isValid) {
		glDeleteVertexArrays(1, &mesh.VAO);
		glDeleteBuffers(1, &mesh.VBO);
		glDeleteBuffers(1, &mesh.EBO);
		mesh = {};
	}
}

GLuint loadCubemap(std::vector<std::string> faces) {
	GLuint textureID;
	glGenTextures(1, &textureID);
	glBindTexture(GL_TEXTURE_CUBE_MAP, textureID);
	int width, height, nrChannels;
	for (size_t i = 0; i < faces.size(); ++i) {
		unsigned char* data = stbi_load(faces[i].c_str(), &width, &height, &nrChannels, 0);
		if (data) {
			glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, 0, GL_RGB, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, data);
			stbi_image_free(data);
		}
		else {
			std::cerr << "Cubemap texture failed to load at path: " << faces[i] << std::endl;
		}
	}
	glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
	glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
	glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
	return textureID;
}

void updateFreeCameraVectors() {
	if (!freeCameraEnabled) {
		glm::vec3 front;
		front.x = cos(glm::radians(camera.freeYaw)) * cos(glm::radians(camera.freePitch));
		front.y = sin(glm::radians(camera.freePitch));
		front.z = sin(glm::radians(camera.freeYaw)) * cos(glm::radians(camera.freePitch));
		camera.freeFront = glm::normalize(front);
		camera.freeRight = glm::normalize(glm::cross(camera.freeFront, camera.worldUp));
		camera.freeUp = glm::normalize(glm::cross(camera.freeRight, camera.freeFront));
		return;
	}

	if (freeCamMode == FIRST_PERSON) {
		glm::vec3 front;
		front.x = cos(glm::radians(camera.freeYaw)) * cos(glm::radians(camera.freePitch));
		front.y = sin(glm::radians(camera.freePitch));
		front.z = sin(glm::radians(camera.freeYaw)) * cos(glm::radians(camera.freePitch));
		camera.freeFront = glm::normalize(front);
		camera.freeRight = glm::normalize(glm::cross(camera.freeFront, camera.worldUp));
		camera.freeUp = glm::normalize(glm::cross(camera.freeRight, camera.freeFront));
	}
	else if (freeCamMode == THIRD_PERSON) {
		glm::mat4 rot = glm::rotate(glm::mat4(1.0f), glm::radians(ship.yaw), glm::vec3(0.0f, 1.0f, 0.0f));
		rot = glm::rotate(rot, glm::radians(ship.pitch), glm::vec3(1.0f, 0.0f, 0.0f));
		rot = glm::rotate(rot, glm::radians(ship.roll), glm::vec3(0.0f, 0.0f, 1.0f));
		glm::vec3 localOffset = glm::vec3(0.0f, 0.5f, 1.0f);
		glm::vec3 worldOffset = glm::vec3(rot * glm::vec4(localOffset, 0.0f));
		camera.freePosition = ship.pos + worldOffset;
		camera.freeFront = glm::normalize(ship.pos - camera.freePosition);
		camera.freeRight = glm::normalize(glm::cross(camera.freeFront, camera.worldUp));
		camera.freeUp = glm::normalize(glm::cross(camera.freeRight, camera.freeFront));
	}
}

void cursor_position_callback(GLFWwindow* window, double xpos, double ypos) {
	if (mouse.isFirst) {
		mouse.lastX = xpos;
		mouse.lastY = ypos;
		mouse.isFirst = false;
	}

	double xoffset = xpos - mouse.lastX;
	double yoffset = mouse.lastY - ypos;
	mouse.lastX = xpos;
	mouse.lastY = ypos;

	if (!freeCameraEnabled && mouse.isDragging) {
		camera.yaw += (float)xoffset * 0.1f;
		camera.pitch -= (float)yoffset * 0.1f;
		if (camera.pitch > 89.0f) camera.pitch = 89.0f;
		if (camera.pitch < -89.0f) camera.pitch = -89.0f;
		return;
	}

	if (!freeCameraEnabled) return;

	if (freeCamMode == FIRST_PERSON) {
		camera.freeYaw += xoffset * camera.freeRotationSpeed;
		camera.freePitch += yoffset * camera.freeRotationSpeed;
		if (camera.freePitch > 89.0f) camera.freePitch = 89.0f;
		if (camera.freePitch < -89.0f) camera.freePitch = -89.0f;
		updateFreeCameraVectors();
	}
	else if (freeCamMode == THIRD_PERSON) {
		float sensitivity = camera.freeRotationSpeed * 2.5f;
		ship.angVel.y += (float)(xoffset * sensitivity);
		ship.angVel.x -= (float)(yoffset * sensitivity);
		float maxAngVel = 360.0f;
		ship.angVel.x = glm::clamp(ship.angVel.x, -maxAngVel, maxAngVel);
		ship.angVel.y = glm::clamp(ship.angVel.y, -maxAngVel, maxAngVel);
		updateFreeCameraVectors();
	}
}

void toggleCameraMode(GLFWwindow* window) {
	freeCameraEnabled = !freeCameraEnabled;
	if (freeCameraEnabled) {
		std::cout << "Free camera mode enabled\n";
		mouse.lastX = WINDOW_WIDTH / 2.0;
		mouse.lastY = WINDOW_HEIGHT / 2.0;
		glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
		mouse.cursorDisabled = true;
		camera.freePosition = camera.position;
		camera.freeYaw = camera.yaw;
		camera.freePitch = camera.pitch;
		updateFreeCameraVectors();
	}
	else {
		std::cout << "Orbital camera mode enabled\n";
		glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
		mouse.cursorDisabled = false;
		updateCameraVectors();
	}
}

void processInput(GLFWwindow* window) {
	if (freeCamMode == FIRST_PERSON && freeCameraEnabled) {
		float velocity = camera.freeMoveSpeed * (float)deltaTime;
		if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) velocity *= 4.0f;

		if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) camera.freePosition += camera.freeFront * velocity;
		if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) camera.freePosition -= camera.freeFront * velocity;
		if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) camera.freePosition -= camera.freeRight * velocity;
		if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) camera.freePosition += camera.freeRight * velocity;
		if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) camera.freePosition += camera.worldUp * velocity;
		if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) camera.freePosition -= camera.worldUp * velocity;
		return;
	}

	if (!(freeCameraEnabled && freeCamMode == THIRD_PERSON)) {
		return;
	}

	float dt = (float)deltaTime;

	float targetThrottle = ship.throttle;
	if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) targetThrottle = glm::clamp(targetThrottle + 1.0f * dt * 3.0f, -1.0f, 1.0f);
	if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) targetThrottle = glm::clamp(targetThrottle - 1.0f * dt * 3.0f, -1.0f, 1.0f);
	if (glfwGetKey(window, GLFW_KEY_W) != GLFW_PRESS && glfwGetKey(window, GLFW_KEY_S) != GLFW_PRESS) {
		targetThrottle = glm::mix(ship.throttle, 0.0f, glm::clamp(dt * 4.0f, 0.0f, 1.0f));
	}
	ship.throttle = glm::clamp(targetThrottle, -1.0f, 1.0f);

	glm::vec3 strafeInput(0.0f);
	if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) strafeInput.x -= 1.0f;
	if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) strafeInput.x += 1.0f;
	if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) strafeInput.y += 1.0f;
	if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) strafeInput.y -= 1.0f;

	float rollInput = 0.0f;
	if (glfwGetKey(window, GLFW_KEY_Z) == GLFW_PRESS) rollInput += 1.0f;
	if (glfwGetKey(window, GLFW_KEY_X) == GLFW_PRESS) rollInput -= 1.0f;

	float boost = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) ? 1.4f : 1.0f;

	glm::mat4 rot = glm::rotate(glm::mat4(1.0f), glm::radians(ship.yaw), glm::vec3(0.0f, 1.0f, 0.0f));
	rot = glm::rotate(rot, glm::radians(ship.pitch), glm::vec3(1.0f, 0.0f, 0.0f));
	rot = glm::rotate(rot, glm::radians(ship.roll), glm::vec3(0.0f, 0.0f, 1.0f));
	glm::vec3 forward = glm::normalize(glm::vec3(rot * glm::vec4(0, 0, -1, 0)));
	glm::vec3 right = glm::normalize(glm::vec3(rot * glm::vec4(1, 0, 0, 0)));
	glm::vec3 up = glm::normalize(glm::cross(right, forward));

	float forwardSpeed = glm::dot(ship.vel, forward);
	float desiredAccel = ship.forwardAccel * ship.throttle * boost;
	if (ship.throttle * forwardSpeed < 0.0f && std::abs(forwardSpeed) > 0.1f) {
		float brakeAccel = ship.brakingForce * (float)dt * boost;
		if (forwardSpeed > 0.0f) forwardSpeed = std::max(0.0f, forwardSpeed - brakeAccel);
		else forwardSpeed = std::min(0.0f, forwardSpeed + brakeAccel);
		forwardSpeed += desiredAccel * dt;
	}
	else {
		forwardSpeed += desiredAccel * dt;
	}

	float maxSpeed = ship.maxSpeed * boost;
	forwardSpeed = glm::clamp(forwardSpeed, -maxSpeed, maxSpeed);

	glm::vec3 lateralVel = ship.vel - forward * glm::dot(ship.vel, forward);

	glm::vec3 strafeAccel = (right * strafeInput.x + up * strafeInput.y) * ship.lateralAccel * boost;
	lateralVel += strafeAccel * dt;
	lateralVel *= glm::max(0.0f, 1.0f - dt * 4.0f);

	ship.vel = forward * forwardSpeed + lateralVel;

	if (std::abs(ship.throttle) < 0.05f) {
		float damp = glm::clamp(1.0f - ship.linearDampingIdle * dt, 0.0f, 1.0f);
		ship.vel *= damp;
	}

	ship.pos += ship.vel * dt;

	if (glm::length(ship.vel) < 0.001f) ship.vel = glm::vec3(0.0f);

	float rollAccel = 1800.0f;
	ship.angVel.z += rollInput * rollAccel * dt;

	if (glfwGetKey(window, GLFW_KEY_UP) == GLFW_PRESS) ship.angVel.x -= ship.angAccel * dt * 0.5f;
	if (glfwGetKey(window, GLFW_KEY_DOWN) == GLFW_PRESS) ship.angVel.x += ship.angAccel * dt * 0.5f;
	if (glfwGetKey(window, GLFW_KEY_LEFT) == GLFW_PRESS) ship.angVel.y -= ship.angAccel * dt * 0.5f;
	if (glfwGetKey(window, GLFW_KEY_RIGHT) == GLFW_PRESS) ship.angVel.y += ship.angAccel * dt * 0.5f;

	ship.angVel.x = glm::clamp(ship.angVel.x, -ship.maxAngVel, ship.maxAngVel);
	ship.angVel.y = glm::clamp(ship.angVel.y, -ship.maxAngVel, ship.maxAngVel);
	ship.angVel.z = glm::clamp(ship.angVel.z, -ship.maxAngVel, ship.maxAngVel);

	ship.yaw += ship.angVel.y * dt;
	ship.pitch += ship.angVel.x * dt;
	ship.roll += ship.angVel.z * dt;
	ship.pitch = glm::clamp(ship.pitch, -89.0f, 89.0f);

	ship.angVel *= glm::max(0.0f, 1.0f - ship.angDrag * dt);

	if (std::abs(rollInput) < 0.01f) {
		ship.roll = glm::mix(ship.roll, 0.0f, glm::clamp(dt * 2.0f, 0.0f, 1.0f));
	}
}

void updateCameraVectors() {
	if (freeCameraEnabled) return;

	if (currentFocus >= 0 && currentFocus < (int)bodies.size()) {
		camera.target = glm::vec3(bodies[currentFocus].position * orbitalScale);
	}
	else if (!bodies.empty()) {
		currentFocus = 0;
		camera.target = glm::vec3(bodies[0].position * orbitalScale);
	}

	float yawRad = glm::radians(camera.yaw);
	float pitchRad = glm::radians(camera.pitch);
	glm::vec3 pos;
	pos.x = camera.radius * cos(yawRad) * cos(pitchRad);
	pos.y = camera.radius * sin(pitchRad);
	pos.z = camera.radius * sin(yawRad) * cos(pitchRad);
	camera.position = pos + camera.target;

	camera.front = glm::normalize(camera.target - camera.position);
	camera.right = glm::normalize(glm::cross(camera.front, camera.worldUp));
	camera.up = glm::normalize(glm::cross(camera.right, camera.front));
}

void renderOrbit(GLuint shader, const Mesh& orbitMesh, const glm::vec3& color, const glm::mat4& view, const glm::mat4& projection, const glm::mat4& model) {
	glUseProgram(shader);
	glUniformMatrix4fv(glGetUniformLocation(shader, "model"), 1, GL_FALSE, glm::value_ptr(model));
	glUniformMatrix4fv(glGetUniformLocation(shader, "view"), 1, GL_FALSE, glm::value_ptr(view));
	glUniformMatrix4fv(glGetUniformLocation(shader, "projection"), 1, GL_FALSE, glm::value_ptr(projection));
	glUniform3fv(glGetUniformLocation(shader, "orbitColor"), 1, glm::value_ptr(color));
	glUniform1f(glGetUniformLocation(shader, "alpha"), 0.1f);

	glEnable(GL_BLEND);
	glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
	glLineWidth(1.5f);
	glBindVertexArray(orbitMesh.VAO);
	glDrawArrays(GL_LINE_STRIP, 0, orbitMesh.indexCount);
	glBindVertexArray(0);
	glDisable(GL_BLEND);
}

void mouse_button_callback(GLFWwindow* window, int button, int action, int mods) {
	if (freeCameraEnabled) return;
	if (button == GLFW_MOUSE_BUTTON_LEFT) {
		if (action == GLFW_PRESS) {
			mouse.isDragging = true;
			glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
			mouse.isFirst = true;
		}
		else if (action == GLFW_RELEASE) {
			mouse.isDragging = false;
			glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
		}
	}
}

void scroll_callback(GLFWwindow* window, double xoffset, double yoffset) {
	if (!freeCameraEnabled) {
		camera.radius -= yoffset * 5.0f;
		if (camera.radius < 2.0f) camera.radius = 2.0f;
		if (camera.radius > 2000.0f) camera.radius = 2000.0f;
	}
	else {
		camera.freeMoveSpeed += yoffset * 10.0f;
		if (camera.freeMoveSpeed < 5.0f) camera.freeMoveSpeed = 5.0f;
	}
}

void framebuffer_size_callback(GLFWwindow* window, int width, int height) {
	glViewport(0, 0, width, height);
}