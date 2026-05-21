import os
import re
import base64
import asyncio
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()



def encode_image(image_path):

    try:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    except Exception as e:
        print(f"Error Encoding {image_path}: {e}")
        return None



def extract_last_tag(text, tag: str):

    if text is None:
        return None

    pattern = rf"<{tag}>(.*?)</{tag}>"
    matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)

    if matches:
        return matches[-1].strip()
    return None



def parse_xml(text):

    try:
        diagnostic_reasoning = extract_last_tag(text, "diagnostic_reasoning")
        final_diagnosis = extract_last_tag(text, "final_diagnosis")

        if not diagnostic_reasoning or not final_diagnosis:
            return {
                "error": "Failed to Extract XML Tags",
                "raw": text,
                "diagnostic_reasoning": diagnostic_reasoning,
                "final_diagnosis": final_diagnosis
            }

        return {
            "diagnostic_reasoning": diagnostic_reasoning,
            "final_diagnosis": final_diagnosis
        }

    except Exception as e:
        return {"error": f"XML Parse Failed: {e}"}



class LLMEvaluator:
    
    def __init__(
            self,
            model_name,
            reasoning_effort=None,
            timeout=600,
            max_retries=10,
            max_tokens=4096
    ):
        self.client = AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
            base_url=os.getenv("OPENAI_API_URL", "https://api.openai.com/v1"),
        )
        self.model = model_name
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.model_name = model_name
        self.max_retries = max_retries
        self.timeout = timeout

        print(f"initialize a Client {self.client} by 'reasoning_effort'= {self.reasoning_effort} and max_tokens= {self.max_tokens}")



    async def create_completion(self, messages, retry_count=0):

        try:
            response = await asyncio.wait_for(
                    self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_completion_tokens=self.max_tokens,
                    reasoning_effort=self.reasoning_effort,
                ), timeout=self.timeout
            )
            return response

        except Exception as e:
            error_msg = str(e).lower()

            is_timeout = "timeout" in error_msg or "timed out" in error_msg
            is_connection = "connection" in error_msg or "network" in error_msg

            if (is_timeout or is_connection) and retry_count < self.max_retries:
                wait_time = (retry_count + 1) * 10

                print(f"⚠️ Error: {e}")
                print(f"🔄 Retry {retry_count + 1}/{self.max_retries} after {wait_time}s...")
                await asyncio.sleep(wait_time)

                return await self.create_completion(messages, retry_count + 1)

            else:
                raise e



    async def run_multi_turn_evaluation(self, case_presentation, images, image_metadata):

        try:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are an experienced physician. You will receive a patient’s basic clinical information, "
                        "followed by the patient’s medical images. Analyze step by step "
                        "and arrive at a final diagnosis. When asked to provide the final answer, "
                        "wrap your response with the specified XML tags."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Please review this medical case presentation.\n\n{case_presentation}\n\n"
                               "Next, I will show you the medical images one by one. Please analyze each image."
                },
            ]

            r0 = await self.create_completion(messages)
            messages.append({"role": "assistant", "content": r0.choices[0].message.content.strip()})

            image_analyses = []

            for i, (path, meta) in enumerate(zip(images, image_metadata)):
                b64 = encode_image(path)
                if not b64:
                    continue

                user_msg = {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Now I'm showing you {meta.get('image_id', f'Image {i + 1}')}, "
                                f"which is a {meta.get('image_type', 'medical image')}. "
                                "What do you observe?"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
                messages.append(user_msg)

                ri = await self.create_completion(messages)
                ans = ri.choices[0].message.content.strip()
                messages.append({"role": "assistant", "content": ans})

                image_analyses.append({
                    "image_id": meta.get("image_id", f"Image {i + 1}"),
                    "image_type": meta.get("image_type", "medical image"),
                    "image_finding": ans,
                })

            final_prompt = {
                "role": "user",
                "content": (
                    "Based on all clinical information and images, please provide your response.\n\n"
                    "Wrap your response with the following XML tags:\n\n"
                    "<diagnostic_reasoning>Your complete reasoning process incorporating all findings</diagnostic_reasoning>\n"
                    "<final_diagnosis>Your final diagnosis based on all findings</final_diagnosis>"
                ),
            }

            messages.append(final_prompt)

            rf = await self.create_completion(messages)
            final_text = rf.choices[0].message.content.strip()
            final_parsed = parse_xml(final_text)

            messages.append({"role": "assistant", "content": final_text})

            cleaned_conversation = []

            for m in messages:
                if isinstance(m["content"], str):
                    cleaned_conversation.append({"role": m["role"], "content": m["content"]})
                else:
                    texts = [p["text"] for p in m["content"] if p.get("type") == "text"]
                    cleaned_conversation.append({"role": m["role"], "content": " ".join(texts)})

            return {
                "case_presentation": case_presentation,
                "individual_image_analyses": image_analyses,
                "final_analysis": final_parsed,
                "model_used": self.model_name,
                "full_conversation": cleaned_conversation,
            }

        except Exception as e:
            return {"error": f"Evaluation Failed: {e}"}



    async def evaluate_case_with_loader(self, case_data):
        
        if case_data is None:
            return {"error": f"Failed to Load Case"}

        return await self.run_multi_turn_evaluation(
            case_data["case_presentation"],
            [img["local_path"] for img in case_data["images"]],
            case_data["image_metadata"],
        )
