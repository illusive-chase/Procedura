"""WebGL1 GLSL ES 1.00 shaders for the Procedura real-time PBR studio viewer.

All 12 shaders (6 programs: backdrop, shadow depth pack, reflective studio floor,
Cook-Torrance GGX + Clearcoat + Glass + Emissive + PMREM IBL + Embree AO + AgX PBR,
legacy Blinn-Phong comparison shader, and wireframe/grid lines) conform strictly to
GLSL ES 1.00 and require zero WebGL2 extensions.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

BG_VS = """
attribute vec2 aPos;
varying vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.9999, 1.0);
}
"""

BG_FS = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
varying vec2 vUv;
uniform vec3 uTopCol;
uniform vec3 uBotCol;
uniform float uVigStrength;

vec3 agxTonemap(vec3 x) {
  mat3 mIn = mat3(
    0.84247906, 0.04232824, 0.04237565,
    0.07843360, 0.87846864, 0.07843360,
    0.07922375, 0.07916613, 0.87914297
  );
  mat3 mOut = mat3(
     1.19687901, -0.05289685, -0.05297164,
    -0.09802088,  1.15190313, -0.09804345,
    -0.09902974, -0.09896118,  1.15107367
  );
  vec3 val = mIn * max(x, vec3(1e-6));
  val = clamp((log2(max(val, vec3(1e-6))) + 12.47393) / 16.5, 0.0, 1.0);
  vec3 x2 = val * val;
  vec3 x4 = x2 * x2;
  val = 15.5 * x4 * x2 - 40.14 * x4 * val + 31.96 * x4
      - 6.868 * x2 * val + 0.4298 * x2 + 0.1191 * val - 0.00232;
  return clamp(mOut * val, 0.0, 1.0);
}

void main() {
  vec3 lin = mix(uBotCol, uTopCol, smoothstep(0.05, 0.95, vUv.y));
  vec2 p = vUv * 2.0 - 1.0;
  float vig = 1.0 - uVigStrength * clamp(dot(p, p) - 0.18, 0.0, 1.6);
  vec3 srgb = agxTonemap(lin * vig * 1.02);
  gl_FragColor = vec4(srgb, 1.0);
}
"""

SHADOW_VS = """
attribute vec3 aPos;
uniform mat4 uLightMVP;
void main() {
  gl_Position = uLightMVP * vec4(aPos, 1.0);
}
"""

SHADOW_FS = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
vec4 packDepth(float v) {
  vec4 enc = vec4(1.0, 255.0, 65025.0, 16581375.0) * v;
  enc = fract(enc);
  enc -= enc.yzww * vec4(1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0, 0.0);
  return enc;
}
void main() {
  gl_FragColor = packDepth(clamp(gl_FragCoord.z, 0.0, 0.99999));
}
"""

FLOOR_VS = """
attribute vec3 aPos;
uniform mat4 uMVP;
uniform mat4 uLightVP;
varying vec3 vPos;
varying vec4 vLightPos;
varying vec4 vClipPos;
void main() {
  vPos = aPos;
  vLightPos = uLightVP * vec4(aPos, 1.0);
  vClipPos = uMVP * vec4(aPos, 1.0);
  gl_Position = vClipPos;
}
"""

FLOOR_FS = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
varying vec3 vPos;
varying vec4 vLightPos;
varying vec4 vClipPos;

uniform sampler2D uShadowTex;
uniform sampler2D uFloorAOTex;
uniform float uFloorAOExtent;
uniform float uFloorAOWeight;
uniform float uHasShadow;
uniform float uShadowTexel;
uniform vec3 uFloorCol;
uniform vec3 uTopCol;
uniform vec3 uBotCol;
uniform float uVigStrength;
uniform float uReflOpacity;
uniform vec3 uCamPos;

float unpackDepth(vec4 c) {
  return dot(c, vec4(1.0, 1.0 / 255.0, 1.0 / 65025.0, 1.0 / 16581375.0));
}

float sampleShadowPCF(vec4 lp) {
  if (uHasShadow < 0.5) return 1.0;
  vec3 sc = lp.xyz / max(lp.w, 1e-5) * 0.5 + 0.5;
  if (sc.x < 0.01 || sc.x > 0.99 || sc.y < 0.01 || sc.y > 0.99 || sc.z > 0.995) return 1.0;
  float cur = sc.z - 0.0025;
  float r = uShadowTexel * 2.8;
  float sum = 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2( 0.000,  0.000) * r)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2( 0.950,  0.310) * r)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2(-0.950, -0.310) * r)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2(-0.310,  0.950) * r)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2( 0.310, -0.950) * r)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2( 0.580, -0.580) * r * 1.45)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2(-0.580,  0.580) * r * 1.45)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2( 0.580,  0.580) * r * 1.45)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2(-0.580, -0.580) * r * 1.45)) ? 1.0 : 0.0;
  return sum / 9.0;
}

vec3 agxTonemap(vec3 x) {
  mat3 mIn = mat3(
    0.84247906, 0.04232824, 0.04237565,
    0.07843360, 0.87846864, 0.07843360,
    0.07922375, 0.07916613, 0.87914297
  );
  mat3 mOut = mat3(
     1.19687901, -0.05289685, -0.05297164,
    -0.09802088,  1.15190313, -0.09804345,
    -0.09902974, -0.09896118,  1.15107367
  );
  vec3 val = mIn * max(x, vec3(1e-6));
  val = clamp((log2(max(val, vec3(1e-6))) + 12.47393) / 16.5, 0.0, 1.0);
  vec3 x2 = val * val;
  vec3 x4 = x2 * x2;
  val = 15.5 * x4 * x2 - 40.14 * x4 * val + 31.96 * x4
      - 6.868 * x2 * val + 0.4298 * x2 + 0.1191 * val - 0.00232;
  return clamp(mOut * val, 0.0, 1.0);
}

void main() {
  float rad = length(vPos.xz);
  float edgeFade = smoothstep(4.8, 1.65, rad);
  if (edgeFade < 0.002) discard;

  vec2 ndc = vClipPos.xy / max(vClipPos.w, 1e-5);
  vec2 suv = ndc * 0.5 + 0.5;
  vec3 bgLin = mix(uBotCol, uTopCol, smoothstep(0.05, 0.95, suv.y));

  float pcf = sampleShadowPCF(vLightPos);
  vec2 aouv = vPos.xz / (2.0 * uFloorAOExtent) + 0.5;
  float bakedAO = 1.0;
  if (aouv.x > 0.0 && aouv.x < 1.0 && aouv.y > 0.0 && aouv.y < 1.0) {
    bakedAO = texture2D(uFloorAOTex, aouv).r;
  }
  float contactAO = mix(1.0, bakedAO, uFloorAOWeight);
  float shadowMul = contactAO * (0.72 + 0.28 * pcf);
  vec3 floorLin = uFloorCol * shadowMul;

  vec3 outLin = mix(bgLin, floorLin, edgeFade);
  float vig = 1.0 - uVigStrength * clamp(dot(ndc, ndc) - 0.18, 0.0, 1.6);
  vec3 srgb = agxTonemap(outLin * vig * 1.02);

  vec3 V = normalize(uCamPos - vPos);
  float fres = pow(1.0 - max(V.y, 0.0), 3.0);
  float reflZone = smoothstep(1.95, 0.65, rad);
  float reflReveal = uReflOpacity * reflZone * (0.55 + 0.75 * fres) * (0.55 + 0.45 * contactAO);
  float alpha = clamp(1.0 - reflReveal, 0.72, 1.0);
  gl_FragColor = vec4(srgb, alpha);
}
"""

PBR_VS = """
attribute vec3 aPos;
attribute vec3 aNorm;
attribute vec2 aAOEdge;

uniform mat4 uMVP;
uniform mat4 uLightVP;
uniform float uMirrorFlag;
uniform float uFloorY;

varying vec3 vPos;
varying vec3 vNorm;
varying vec2 vAOEdge;
varying vec4 vLightPos;
varying vec4 vClipPos;

void main() {
  vPos = aPos;
  vNorm = aNorm;
  vAOEdge = aAOEdge;
  vLightPos = uLightVP * vec4(aPos, 1.0);
  vec3 drawPos = aPos;
  if (uMirrorFlag > 0.5) {
    drawPos.y = 2.0 * uFloorY - aPos.y;
  }
  vClipPos = uMVP * vec4(drawPos, 1.0);
  gl_Position = vClipPos;
}
"""

PBR_FS = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif

varying vec3 vPos;
varying vec3 vNorm;
varying vec2 vAOEdge;
varying vec4 vLightPos;
varying vec4 vClipPos;

uniform sampler2D uEnvTex;
uniform sampler2D uShadowTex;
uniform float uHasShadow;
uniform float uShadowTexel;

uniform vec3 uCamPos;
uniform vec3 uColor;
uniform vec3 uEmissive;
uniform float uRoughness;
uniform float uMetalness;
uniform float uClearcoat;
uniform float uWear;
uniform float uDirt;
uniform float uMatType;      // 0=painted/plastic, 1=metal, 2=rubber/leather, 3=glass, 4=emissive
uniform float uAlpha;
uniform float uHighlight;
uniform float uStudioDark;   // 0=studio light, 1=dark showroom
uniform float uMirrorFlag;
uniform float uFloorY;
uniform vec3 uFloorCol;
uniform float uVigStrength;

const float PI = 3.14159265;

vec3 srgbToLinear(vec3 c) {
  vec3 cc = clamp(c, 0.0, 1.0);
  vec3 lo = cc / 12.92;
  vec3 hi = pow((cc + 0.055) / 1.055, vec3(2.4));
  return mix(lo, hi, step(vec3(0.04045), cc));
}

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

vec4 noise3DGrad(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  vec3 u = f * f * (3.0 - 2.0 * f);
  vec3 du = 6.0 * f * (1.0 - f);

  float a = hash31(i + vec3(0.0, 0.0, 0.0));
  float b = hash31(i + vec3(1.0, 0.0, 0.0));
  float c = hash31(i + vec3(0.0, 1.0, 0.0));
  float d = hash31(i + vec3(1.0, 1.0, 0.0));
  float e = hash31(i + vec3(0.0, 0.0, 1.0));
  float g = hash31(i + vec3(1.0, 0.0, 1.0));
  float h = hash31(i + vec3(0.0, 1.0, 1.0));
  float k = hash31(i + vec3(1.0, 1.0, 1.0));

  float k0 = a;
  float k1 = b - a;
  float k2 = c - a;
  float k3 = e - a;
  float k4 = a - b - c + d;
  float k5 = a - c - e + h;
  float k6 = a - b - e + g;
  float k7 = -a + b + c - d + e - g - h + k;

  float val = k0 + k1 * u.x + k2 * u.y + k3 * u.z
            + k4 * u.x * u.y + k5 * u.y * u.z + k6 * u.z * u.x
            + k7 * u.x * u.y * u.z;
  vec3 grad = du * vec3(
    k1 + k4 * u.y + k6 * u.z + k7 * u.y * u.z,
    k2 + k5 * u.z + k4 * u.x + k7 * u.z * u.x,
    k3 + k6 * u.x + k5 * u.y + k7 * u.x * u.y
  );
  return vec4(val, grad);
}

vec2 dirToEquirect(vec3 d) {
  float u = atan(d.x, d.z) * 0.15915494 + 0.5;
  float v = acos(clamp(d.y, -1.0, 1.0)) * 0.31830989;
  return vec2(u, v);
}

vec3 sampleEnvBand(vec3 d, float bandIdx) {
  vec2 uv = dirToEquirect(d);
  float vLocal = clamp(uv.y, 0.0078125, 0.9921875);
  float vAtlas = (bandIdx + vLocal) * 0.125;
  vec4 t = texture2D(uEnvTex, vec2(uv.x, vAtlas));
  vec3 s = t.rgb * t.a;
  return s * s * 32.0;
}

vec3 sampleEnvSpecular(vec3 R, float rough) {
  float lvl = clamp(rough, 0.0, 1.0) * 4.0;
  float b0 = floor(lvl);
  float b1 = min(b0 + 1.0, 4.0);
  float f = lvl - b0;
  return mix(sampleEnvBand(R, b0), sampleEnvBand(R, b1), f);
}

vec3 envBRDFApprox(vec3 f0, float rough, float NoV) {
  vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
  vec4 c1 = vec4( 1.0,  0.0425,  1.040, -0.040);
  vec4 r = rough * c0 + c1;
  float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
  vec2 ab = vec2(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + ab.y;
}

float unpackDepth(vec4 c) {
  return dot(c, vec4(1.0, 1.0 / 255.0, 1.0 / 65025.0, 1.0 / 16581375.0));
}

float sampleSelfShadow(vec4 lp, float NoL) {
  if (uHasShadow < 0.5 || uMirrorFlag > 0.5) return 1.0;
  vec3 sc = lp.xyz / max(lp.w, 1e-5) * 0.5 + 0.5;
  if (sc.x < 0.01 || sc.x > 0.99 || sc.y < 0.01 || sc.y > 0.99 || sc.z > 0.995) return 1.0;
  float bias = max(0.0055 * (1.0 - NoL), 0.0022);
  float cur = sc.z - bias;
  float r = uShadowTexel * 1.85;
  float sum = 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2( 0.92,  0.38) * r)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2(-0.92, -0.38) * r)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2(-0.38,  0.92) * r)) ? 1.0 : 0.0;
  sum += cur <= unpackDepth(texture2D(uShadowTex, sc.xy + vec2( 0.38, -0.92) * r)) ? 1.0 : 0.0;
  return sum * 0.2;
}

vec3 ggxDirect(vec3 N, vec3 V, vec3 L, vec3 Lcol, vec3 albedo, float rough, float metal, vec3 f0, float coat) {
  vec3 H = normalize(L + V);
  float NoL = max(dot(N, L), 0.0);
  if (NoL <= 0.0) return vec3(0.0);
  float NoV = max(dot(N, V), 1e-4);
  float NoH = max(dot(N, H), 0.0);
  float VoH = max(dot(V, H), 0.0);

  float a = max(rough * rough, 0.002);
  float a2 = a * a;
  float den = NoH * NoH * (a2 - 1.0) + 1.0;
  float D = a2 / (PI * den * den + 1e-6);

  float k = (rough + 1.0) * (rough + 1.0) * 0.125;
  float G = (NoV / (NoV * (1.0 - k) + k)) * (NoL / (NoL * (1.0 - k) + k));
  float fPow = pow(clamp(1.0 - VoH, 0.0, 1.0), 5.0);
  vec3 F = f0 + (1.0 - f0) * fPow;

  vec3 spec = (D * G * F) / (4.0 * NoV * NoL + 1e-4);
  vec3 kD = (1.0 - F) * (1.0 - metal);
  vec3 base = (kD * albedo / PI + spec) * NoL * Lcol;

  if (coat > 0.01) {
    float ac2 = 0.00004096;
    float cden = NoH * NoH * (ac2 - 1.0) + 1.0;
    float Dc = ac2 / (PI * cden * cden + 1e-6);
    float Fc = 0.04 + 0.96 * fPow;
    vec3 cc = vec3(Dc * 0.25 * Fc) * NoL * Lcol * coat;
    return base * (1.0 - coat * Fc) + cc;
  }
  return base;
}

vec3 agxTonemap(vec3 x) {
  mat3 mIn = mat3(
    0.84247906, 0.04232824, 0.04237565,
    0.07843360, 0.87846864, 0.07843360,
    0.07922375, 0.07916613, 0.87914297
  );
  mat3 mOut = mat3(
     1.19687901, -0.05289685, -0.05297164,
    -0.09802088,  1.15190313, -0.09804345,
    -0.09902974, -0.09896118,  1.15107367
  );
  vec3 val = mIn * max(x, vec3(1e-6));
  val = clamp((log2(max(val, vec3(1e-6))) + 12.47393) / 16.5, 0.0, 1.0);
  vec3 x2 = val * val;
  vec3 x4 = x2 * x2;
  val = 15.5 * x4 * x2 - 40.14 * x4 * val + 31.96 * x4
      - 6.868 * x2 * val + 0.4298 * x2 + 0.1191 * val - 0.00232;
  vec3 srgb = clamp(mOut * val, 0.0, 1.0);
  vec3 lin = pow(srgb, vec3(2.2));
  float lum = dot(lin, vec3(0.2126, 0.7152, 0.0722));
  lin = clamp(vec3(lum) + (lin - vec3(lum)) * 1.12, 0.0, 1.0);
  return pow(lin, vec3(1.0 / 2.2));
}

void main() {
  if (uMirrorFlag > 0.5) {
    if (vPos.y - uFloorY > 0.82 || length(vPos.xz) > 1.85) discard;
  }

  vec3 V = normalize(uCamPos - vPos);
  vec3 N = normalize(vNorm);
  if (dot(N, V) < 0.0) N = -N;

  float ao = vAOEdge.x;
  float edge = vAOEdge.y;

  vec3 nCoord = (abs(uMatType - 1.0) < 0.5)
    ? (vPos * vec3(20.0, 66.0, 66.0))
    : (abs(uMatType - 2.0) < 0.5)
      ? (vPos * 78.0)
      : (vPos * 46.0);
  vec4 n4 = noise3DGrad(nCoord);
  float microNoise = n4.x;
  float bumpAmp = (abs(uMatType - 3.0) < 0.5) ? 0.0
                : (abs(uMatType - 2.0) < 0.5) ? 0.042
                : (0.016 + 0.08 * uDirt + 0.09 * uWear);
  vec3 projGrad = n4.yzw - N * dot(n4.yzw, N);
  N = normalize(N - projGrad * bumpAmp);

  vec3 baseLin = srgbToLinear(uColor);

  float occ = 1.0 - ao;
  float dirtMask = clamp(occ * (0.22 + 2.4 * uDirt), 0.0, 0.70);
  baseLin = mix(baseLin, vec3(0.0018, 0.0016, 0.0014), dirtMask);

  float rough = clamp(uRoughness + (microNoise - 0.5) * 0.08 + dirtMask * 0.16 - edge * 0.08, 0.04, 0.98);
  float edgeLift = clamp(edge * (0.012 + 0.45 * uWear), 0.0, 0.10);
  baseLin = mix(baseLin, vec3(0.045, 0.044, 0.043), edgeLift);

  float NoV = max(dot(N, V), 1e-4);
  vec3 R = reflect(-V, N);
  vec3 F0 = mix(vec3(0.04), baseLin, uMetalness);

  float diffScale = mix(0.88, 0.78, uStudioDark);
  float specScale = mix(1.22, 1.15, uStudioDark);
  vec3 irr = sampleEnvBand(N, 5.0);
  vec3 pref = sampleEnvSpecular(R, rough);
  float fresNoV = pow(clamp(1.0 - NoV, 0.0, 1.0), 5.0);
  vec3 F_ibl = F0 + (max(vec3(1.0 - rough), F0) - F0) * fresNoV;
  vec3 kD_ibl = (1.0 - F_ibl) * (1.0 - uMetalness);
  float specOcc = clamp(pow(NoV + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.22, 1.0);
  vec3 specIBL = pref * envBRDFApprox(F0, rough, NoV) * specOcc * specScale;
  vec3 diffIBL = kD_ibl * baseLin * irr * ao * diffScale;
  vec3 ibl = diffIBL + specIBL;

  if (uClearcoat > 0.01) {
    float Fc = 0.04 + 0.96 * fresNoV;
    vec3 ccPref = sampleEnvBand(R, 0.0);
    ibl = ibl * (1.0 - uClearcoat * Fc) + ccPref * Fc * (uClearcoat * 1.65) * specOcc * specScale;
  }

  if (abs(uMatType - 3.0) < 0.5) {
    vec3 gPref = sampleEnvSpecular(R, max(uRoughness, 0.04));
    float fg = 0.05 + 0.95 * fresNoV;
    ibl = baseLin * irr * 0.30 * (1.0 - fg) + gPref * (0.25 + 1.05 * fg) * specScale;
  }

  vec3 L_key  = normalize(vec3( 0.65, 1.45,  1.05));
  vec3 L_fill = normalize(vec3(-1.30, 0.70,  0.50));
  vec3 L_rim  = normalize(vec3( 0.00, 1.40, -1.30));

  float shKey = sampleSelfShadow(vLightPos, max(dot(N, L_key), 0.0));
  float shSoft = 0.38 + 0.62 * shKey;

  vec3 direct =
    ggxDirect(N, V, L_key,  vec3(1.00, 0.96, 0.90) * 1.75, baseLin, rough, uMetalness, F0, uClearcoat) * shSoft +
    ggxDirect(N, V, L_fill, vec3(0.88, 0.94, 1.00) * 0.38, baseLin, rough, uMetalness, F0, uClearcoat) * (0.45 + 0.55 * ao) +
    ggxDirect(N, V, L_rim,  vec3(1.00, 1.00, 1.00) * 1.25, baseLin, rough, uMetalness, F0, uClearcoat) * (0.35 + 0.65 * ao);

  vec3 emLin = srgbToLinear(uEmissive) * 4.5;
  vec3 colLin = ibl + direct + emLin;

  if (uHighlight > 0.01) {
    float rim = pow(1.0 - NoV, 2.4);
    colLin += vec3(0.08, 0.58, 0.95) * rim * uHighlight * 0.95;
    colLin = mix(colLin, colLin * 1.12 + vec3(0.02, 0.08, 0.14), uHighlight * 0.40);
  }

  if (uMirrorFlag > 0.5) {
    float h = max(0.0, vPos.y - uFloorY);
    float fade = exp(-3.4 * h) * smoothstep(1.85, 0.70, length(vPos.xz));
    colLin = mix(uFloorCol, colLin, fade);
  }

  vec2 ndc = vClipPos.xy / max(vClipPos.w, 1e-5);
  float vig = 1.0 - uVigStrength * clamp(dot(ndc, ndc) - 0.18, 0.0, 1.6);
  vec3 srgb = agxTonemap(colLin * vig * 1.02);

  gl_FragColor = vec4(srgb, uAlpha);
}
"""

LEGACY_VS = """
attribute vec3 aPos;
attribute vec3 aNorm;
uniform mat4 uMVP;
varying vec3 vNorm;
varying vec3 vPos;
void main() {
  vPos = aPos;
  vNorm = aNorm;
  gl_Position = uMVP * vec4(aPos, 1.0);
}
"""

LEGACY_FS = """
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
varying vec3 vNorm;
varying vec3 vPos;
uniform vec3 uCamPos;
uniform vec3 uColor;
uniform vec3 uEmissive;
uniform float uRoughness;
uniform float uMetalness;
uniform float uAlpha;
uniform float uHighlight;
void main() {
  vec3 N = normalize(vNorm);
  vec3 V = normalize(uCamPos - vPos);
  if (dot(N, V) < 0.0) N = -N;
  vec3 L1 = normalize(vec3(0.65, 0.85, 0.55));
  vec3 L2 = normalize(vec3(-0.75, 0.35, -0.45));
  vec3 L3 = normalize(vec3(0.0, -0.8, 0.35));
  float ndl1 = max(dot(N, L1), 0.0);
  float ndl2 = max(dot(N, L2), 0.0);
  float ndl3 = max(dot(N, L3), 0.0);
  float hemi = 0.5 + 0.5 * N.y;
  vec3 amb = mix(vec3(0.18, 0.20, 0.25), vec3(0.42, 0.46, 0.54), hemi);
  vec3 H1 = normalize(L1 + V);
  vec3 H2 = normalize(L2 + V);
  float shininess = mix(96.0, 6.0, clamp(uRoughness, 0.05, 1.0));
  float spec1 = pow(max(dot(N, H1), 0.0), shininess) * mix(0.95, 0.12, uRoughness);
  float spec2 = pow(max(dot(N, H2), 0.0), shininess * 0.7) * mix(0.45, 0.06, uRoughness);
  vec3 diffColor = uColor * (1.0 - 0.55 * uMetalness);
  vec3 specColor = mix(vec3(1.0), uColor * 1.15 + 0.12, uMetalness);
  vec3 col = diffColor * (amb + 0.82 * ndl1 + 0.34 * ndl2 + 0.14 * ndl3)
           + specColor * (spec1 * 0.9 + spec2 * 0.45) + uEmissive;
  float rim = pow(1.0 - max(dot(N, V), 0.0), 2.6);
  col += vec3(0.22, 0.78, 1.0) * rim * (0.14 + 0.65 * uHighlight);
  col = mix(col, col * 1.15 + vec3(0.06, 0.14, 0.20), uHighlight * 0.55);
  col = col / (col + vec3(0.85)) * 1.65;
  gl_FragColor = vec4(col, uAlpha);
}
"""

LINE_VS = """
attribute vec3 aPos;
uniform mat4 uMVP;
void main() { gl_Position = uMVP * vec4(aPos, 1.0); }
"""

LINE_FS = """
precision mediump float;
uniform vec4 uColor;
void main() { gl_FragColor = uColor; }
"""

SHADER_MAP: dict[str, str] = {
    "BG_VS": BG_VS,
    "BG_FS": BG_FS,
    "SHADOW_VS": SHADOW_VS,
    "SHADOW_FS": SHADOW_FS,
    "FLOOR_VS": FLOOR_VS,
    "FLOOR_FS": FLOOR_FS,
    "PBR_VS": PBR_VS,
    "PBR_FS": PBR_FS,
    "LEGACY_VS": LEGACY_VS,
    "LEGACY_FS": LEGACY_FS,
    "LINE_VS": LINE_VS,
    "LINE_FS": LINE_FS,
}


def find_glslang_validator() -> str | None:
    """Locate glslangValidator on PATH or in common sibling conda environments."""
    found = shutil.which("glslangValidator")
    if found:
        return found
    for candidate in (
        Path.home() / "miniforge3/envs/mvs/bin/glslangValidator",
        Path.home() / "miniconda3/envs/mvs/bin/glslangValidator",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def validate_shaders(glslang_path: str | None = None) -> int:
    """Compile-check all 12 GLSL ES 1.00 shaders via glslangValidator.

    Returns the number of shaders validated, or raises RuntimeError on error.
    """
    exe = glslang_path or find_glslang_validator()
    if not exe:
        raise FileNotFoundError("glslangValidator not found")
    pairs = [
        ("bg", BG_VS, BG_FS),
        ("shadow", SHADOW_VS, SHADOW_FS),
        ("floor", FLOOR_VS, FLOOR_FS),
        ("pbr", PBR_VS, PBR_FS),
        ("legacy", LEGACY_VS, LEGACY_FS),
        ("line", LINE_VS, LINE_FS),
    ]
    count = 0
    with tempfile.TemporaryDirectory(prefix="procedura-viz-glsl-") as td:
        for name, vs, fs in pairs:
            for ext, src in (("vert", vs), ("frag", fs)):
                p = Path(td) / f"{name}.{ext}"
                p.write_text("#version 100\n" + src.lstrip(), encoding="utf-8")
                res = subprocess.run([exe, str(p)], capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(
                        f"GLSL ES 1.00 validation failed for {name}.{ext}:\n{res.stdout}\n{res.stderr}"
                    )
                count += 1
    return count
