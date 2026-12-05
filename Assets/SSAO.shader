Shader "Hidden/SSAO/Template"
{
    SubShader
    {
        Tags { "RenderPipeline" = "UniversalPipeline" }

        Pass
        {
            Name "SSAO Template"
            ZTest Always
            ZWrite Off
            Cull Off

            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DeclareDepthTexture.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/DeclareNormalsTexture.hlsl"
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/GlobalSamplers.hlsl"

            TEXTURE2D_X(_BlitTexture);

            CBUFFER_START(UnityPerMaterial)
                float _SSAO_Radius;
                float _SSAO_SampleCount;
                float _SSAO_Intensity;
                float _SSAO_DisplayMode;
            CBUFFER_END

            struct Attributes
            {
                uint vertexID : SV_VertexID;
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
            };

            Varyings Vert(Attributes input)
            {
                Varyings output;
                output.positionCS = GetFullScreenTriangleVertexPosition(input.vertexID);
                output.uv = GetFullScreenTriangleTexCoord(input.vertexID);
                return output;
            }

            float3 ReconstructWorldPosition(float2 uv, float deviceDepth)
            {
                return ComputeWorldSpacePosition(uv, deviceDepth, UNITY_MATRIX_I_VP);
            }

            float EvaluateAO(float2 uv, float deviceDepth, float3 normalWS, float3 positionWS)
            {
                float radius = max(_SSAO_Radius, 0.01);

                int sampleCount = clamp(
                    (int)_SSAO_SampleCount,
                    1,
                    64
                );

                normalWS = normalize(normalWS);
                float2 pixel = floor(uv * _ScaledScreenParams.xy);

                float randomAngle = frac(
                    sin(dot(pixel, float2(12.9898, 78.233)))
                    * 43758.5453
                ) * 6.2831853;

                float3 randomVector = float3(
                    cos(randomAngle),
                    sin(randomAngle),
                    0.0
                );

                float3 tangent =
                    randomVector -
                    normalWS * dot(randomVector, normalWS);

                if (dot(tangent, tangent) < 0.001)
                {
                    float3 fallbackAxis =
                        abs(normalWS.y) < 0.99
                        ? float3(0, 1, 0)
                        : float3(1, 0, 0);

                    tangent = cross(fallbackAxis, normalWS);
                }

                tangent = normalize(tangent);

                float3 bitangent = normalize(
                    cross(normalWS, tangent)
                );

                float blockedWeight = 0.0;
                float totalWeight = 0.0;

                float centerEyeDepth = LinearEyeDepth(
                    deviceDepth,
                    _ZBufferParams
                );

                for (int i = 0; i < 64; i++)
                {
                    if (i >= sampleCount)
                        break;

                    float u = (i + 0.5) / sampleCount;

                    float z = u;

                    float radial = sqrt(
                        max(0.0, 1.0 - z * z)
                    );

                    float phi = i * 2.39996323;

                    float3 localDirection = float3(
                        radial * cos(phi),
                        radial * sin(phi),
                        z
                    );

                    float3 sampleDirection =
                        tangent * localDirection.x +
                        bitangent * localDirection.y +
                        normalWS * localDirection.z;

                    sampleDirection = normalize(sampleDirection);

                    float weight = max(
                        dot(normalWS, sampleDirection),
                        0.0
                    );

                    float3 samplePositionWS =
                        positionWS + sampleDirection * radius;

                    float4 sampleClip =
                        TransformWorldToHClip(samplePositionWS);

                    if (sampleClip.w <= 0.0001)
                        continue;

                    float4 sampleScreen =
                        ComputeScreenPos(sampleClip);

                    float2 sampleUV =
                        sampleScreen.xy / sampleScreen.w;

                    if (
                        sampleUV.x < 0.0 ||
                        sampleUV.x > 1.0 ||
                        sampleUV.y < 0.0 ||
                        sampleUV.y > 1.0
                    )
                    {
                        continue;
                    }

                    float sceneDepth = SampleSceneDepth(sampleUV);

                    #if UNITY_REVERSED_Z

                        if (sceneDepth <= 0.00001)
                            continue;

                    #else

                        if (sceneDepth >= 0.99999)
                            continue;

                    #endif

                    float sceneEyeDepth = LinearEyeDepth(
                        sceneDepth,
                        _ZBufferParams
                    );

                    float sampleEyeDepth = -TransformWorldToView(
                        samplePositionWS
                    ).z;

                    float occluded = 0.0;

                    if (sceneEyeDepth < sampleEyeDepth - 0.025)
                    {
                        occluded = 1.0;
                    }

                    float depthDifference = abs(
                        centerEyeDepth - sceneEyeDepth
                    );

                    float rangeWeight = saturate(
                        radius / max(depthDifference, 0.0001)
                    );

                    blockedWeight +=
                        occluded * weight * rangeWeight;

                    totalWeight += weight;
                }

                float ao = 1.0;

                if (totalWeight > 0.0001)
                {
                    ao = 1.0 - blockedWeight / totalWeight;
                }

                return saturate(ao);
            }

            half4 Frag(Varyings input) : SV_Target
            {
                float4 source = SAMPLE_TEXTURE2D_X(_BlitTexture, sampler_LinearClamp, input.uv);
                float deviceDepth = SampleSceneDepth(input.uv);
                float3 normalWS = SampleSceneNormals(input.uv);
                float3 positionWS = ReconstructWorldPosition(input.uv, deviceDepth);
                float ao = EvaluateAO(input.uv, deviceDepth, normalWS, positionWS);

                if (_SSAO_DisplayMode > 0.5)
                    return half4(ao, ao, ao, 1.0);

                float effect = lerp(1.0, ao, saturate(_SSAO_Intensity));
                return half4(source.rgb * effect, source.a);
            }
            ENDHLSL
        }
    }
}
