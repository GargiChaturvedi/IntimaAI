"""
Bedrock Model Invocation — Medical Coding Agent
Called on every request from the backend (app.py)
"""

import boto3
import json
from typing import Optional

# ─── CONFIG — update after RFT job completes ────────────────────────────────
AWS_REGION       = "us-east-1"
AWS_ACCOUNT_ID   = "YOUR_ACCOUNT_ID"

# Paste your Custom Model ARN here after rft_job.py completes
CUSTOM_MODEL_ARN = (
    f"arn:aws:bedrock:{AWS_REGION}:{AWS_ACCOUNT_ID}:"
    "custom-model/nova-medical-coder-v1"
)

GATEWAY_ID = "YOUR_GATEWAY_ID"  # From gateway_config.json after gateway_setup.py
# ────────────────────────────────────────────────────────────────────────────

bedrock_runtime = boto3.client("bedrock-runtime", region_name=AWS_REGION)

SYSTEM_PROMPT = """You are a certified medical coding assistant specializing in ICD-10-CM, 
ICD-10-PCS, and CPT coding. You assign accurate medical codes based on clinical documentation 
and apply payer-specific coverage policies.

For each request:
1. Identify all relevant diagnoses and procedures
2. Assign the most specific ICD-10 and/or CPT codes
3. Provide a brief rationale for each code
4. Flag any payer policy considerations if relevant

Format your response as:
ICD-10 Codes: [code] — [description]
CPT Codes: [code] — [description]  
Rationale: [brief explanation]
Payer Notes: [any coverage/prior auth flags]"""


def build_prompt(task: str, content: str, payer: Optional[str] = None) -> str:
    """Build task-specific prompts."""

    if task == "icd10":
        return (
            f"Clinical Note:\n{content}\n\n"
            "Assign all applicable ICD-10-CM diagnosis codes with rationale."
        )
    elif task == "cpt":
        return (
            f"Clinical Note / Procedure Description:\n{content}\n\n"
            "Assign the appropriate CPT procedure codes with rationale."
        )
    elif task == "payer_policy":
        payer_str = f"Payer: {payer}\n" if payer else ""
        return (
            f"{payer_str}"
            f"Clinical Scenario:\n{content}\n\n"
            "Will this claim be approved or denied based on payer policy? "
            "Cite the specific policy criteria."
        )
    else:
        return content


def invoke_medical_coder(
    task: str,
    content: str,
    payer: Optional[str] = None,
    use_gateway: bool = False
) -> dict:
    """
    Invoke the fine-tuned medical coding model.

    Args:
        task: One of 'icd10', 'cpt', 'payer_policy'
        content: Clinical note or scenario text
        payer: Payer name for payer_policy tasks
        use_gateway: Whether to route through AgentCore Gateway for MCP tools

    Returns:
        dict with 'result' (str) and 'task' (str)
    """
    prompt = build_prompt(task, content, payer)

    request_body = {
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "system": [
            {"text": SYSTEM_PROMPT}
        ],
        "inferenceConfig": {
            "maxTokens": 1024,
            "temperature": 0.1,   # Low temp = more deterministic for coding
            "topP": 0.9
        }
    }

    # Route through AgentCore Gateway if MCP tools needed (e.g., live EHR lookup)
    model_id = CUSTOM_MODEL_ARN
    if use_gateway and GATEWAY_ID != "YOUR_GATEWAY_ID":
        model_id = f"bedrock-agentcore:{GATEWAY_ID}/{CUSTOM_MODEL_ARN}"

    response = bedrock_runtime.invoke_model(
        modelId=model_id,
        body=json.dumps(request_body),
        contentType="application/json",
        accept="application/json"
    )

    response_body = json.loads(response["body"].read())
    result_text = response_body["output"]["message"]["content"][0]["text"]

    return {
        "task": task,
        "result": result_text
    }


def invoke_full_coding_analysis(clinical_note: str, payer: Optional[str] = None) -> dict:
    """
    Run a full coding analysis — ICD-10, CPT, and payer policy check in one call.
    Use this for the 'full analysis' endpoint.
    """
    combined_prompt = (
        f"Clinical Note:\n{clinical_note}\n\n"
        f"{'Payer: ' + payer + chr(10) if payer else ''}"
        "Perform a complete medical coding analysis:\n"
        "1. Assign all ICD-10-CM diagnosis codes\n"
        "2. Assign CPT procedure codes\n"
        "3. Flag any payer coverage or prior authorization requirements\n"
        "4. Provide rationale for each code assigned"
    )

    request_body = {
        "messages": [{"role": "user", "content": combined_prompt}],
        "system": [{"text": SYSTEM_PROMPT}],
        "inferenceConfig": {
            "maxTokens": 2048,
            "temperature": 0.1,
            "topP": 0.9
        }
    }

    response = bedrock_runtime.invoke_model(
        modelId=CUSTOM_MODEL_ARN,
        body=json.dumps(request_body),
        contentType="application/json",
        accept="application/json"
    )

    response_body = json.loads(response["body"].read())
    result_text = response_body["output"]["message"]["content"][0]["text"]

    return {"task": "full_analysis", "result": result_text}