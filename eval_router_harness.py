#!/usr/bin/env python3
"""
Router Intent Accuracy Benchmark Evaluation Harness

This script tests the performance and accuracy of the initial_router chain
against a set of test cases with expected intent outputs.
"""

import sys
import time
from typing import List, Dict, Any

from app.backend.src.chatbot.chatbot import get_parameters
from app.backend.src.chains.initial_router import _get_initial_router_model_call_chain

# Benchmark dataset: Query, expected intent, and optional conversation context
BENCHMARK_DATASET: List[Dict[str, Any]] = [
    {
        "id": 1,
        "query": "Hola buenas tardes",
        "conversation": "",
        "expected_intent": "INTENCION_SALUDO",
        "category": "Greeting",
    },
    {
        "id": 2,
        "query": "¡Hola Iris! ¿Cómo estás?",
        "conversation": "",
        "expected_intent": "INTENCION_SALUDO",
        "category": "Greeting",
    },
    {
        "id": 3,
        "query": "Hasta luego, muchas gracias por tu ayuda",
        "conversation": "Usuario: Hola\nIris: ¡Hola! Te puedo ayudar a encontrar el producto ideal.",
        "expected_intent": "INTENCION_DESPEDIDA",
        "category": "Farewell",
    },
    {
        "id": 4,
        "query": "Adiós, ya no necesito nada más",
        "conversation": "",
        "expected_intent": "INTENCION_DESPEDIDA",
        "category": "Farewell",
    },
    {
        "id": 5,
        "query": "Estoy buscando una televisión Smart TV de 55 pulgadas",
        "conversation": "",
        "expected_intent": "INTENCION_RECOMENDACION_PRODUCTO",
        "category": "Product Recommendation",
    },
    {
        "id": 6,
        "query": "Quiero comprar unos tenis para correr talla 28 de hombre",
        "conversation": "",
        "expected_intent": "INTENCION_RECOMENDACION_PRODUCTO",
        "category": "Product Recommendation",
    },
    {
        "id": 7,
        "query": "Sí, me interesa que sea de color azul y marca Nike",
        "conversation": "Iris: ¿Algún color o marca en especial que prefieras?\n",
        "expected_intent": "INTENCION_RECOMENDACION_PRODUCTO",
        "category": "Product Recommendation (Contextual)",
    },
    {
        "id": 8,
        "query": "Cuál es el horario de atención de la tienda en Centro?",
        "conversation": "",
        "expected_intent": "INTENCION_PREGUNTAS_FRECUENTES",
        "category": "FAQ / Store Info",
    },
    {
        "id": 9,
        "query": "Quiero saber el estatus de mi pedido #12345",
        "conversation": "",
        "expected_intent": "INTENCION_PREGUNTAS_FRECUENTES",
        "category": "FAQ / Order Tracking",
    },
    {
        "id": 10,
        "query": "asfkjaskfjsldf 123908!@#$",
        "conversation": "",
        "expected_intent": "INTENCION_FALLBACK",
        "category": "Gibberish / Fallback",
    },
    {
        "id": 11,
        "query": "Cuéntame un chiste de políticos",
        "conversation": "",
        "expected_intent": "INTENCION_FALLBACK",
        "category": "Out of scope / Fallback",
    },
]


def run_benchmark():
    print("=" * 80)
    print("  ROUTER INTENT ACCURACY BENCHMARK EVALUATION HARNESS  ")
    print("=" * 80)
    print(f"Total Test Cases: {len(BENCHMARK_DATASET)}\n")

    params = get_parameters()
    
    # Instantiate the initial router chain
    router_chain = _get_initial_router_model_call_chain(
        prompt_filename=params.get("initial_router_prompt_filename"),
        model_name=params.get("initial_router_model_name"),
        max_output_tokens=params.get("initial_router_max_output_tokens"),
        temperature=0.0,  # Deterministic output for benchmarking
        top_p=params.get("initial_router_top_p"),
        top_k=params.get("initial_router_top_k"),
        project_id=params.get("project_id"),
    )

    passed = 0
    failed = 0
    results = []

    start_time = time.time()

    for idx, case in enumerate(BENCHMARK_DATASET, start=1):
        query = case["query"]
        conv = case.get("conversation", "")
        expected = case["expected_intent"]
        category = case.get("category", "General")

        print(f"[{idx}/{len(BENCHMARK_DATASET)}] Running: '{query[:45]}...' ({category})")

        try:
            raw_prediction = router_chain.invoke({"conversation": conv, "query": query})
            predicted_intent = raw_prediction.strip()
        except Exception as e:
            predicted_intent = f"ERROR: {str(e)}"

        is_match = (predicted_intent == expected)
        if is_match:
            passed += 1
            status_str = "PASS"
        else:
            failed += 1
            status_str = "FAIL"

        results.append({
            "id": case["id"],
            "query": query,
            "category": category,
            "expected": expected,
            "predicted": predicted_intent,
            "status": status_str,
        })

    total_time = time.time() - start_time
    accuracy = (passed / len(BENCHMARK_DATASET)) * 100 if BENCHMARK_DATASET else 0

    print("\n" + "=" * 80)
    print("  BENCHMARK SUMMARY RESULTS  ")
    print("=" * 80)
    header = f"| {'ID':<3} | {'Category':<30} | {'Expected Intent':<32} | {'Predicted Intent':<32} | {'Status':<6} |"
    print(header)
    print("-" * len(header))

    for r in results:
        exp_short = r['expected'][:30]
        pred_short = r['predicted'][:30]
        cat_short = r['category'][:28]
        print(f"| {r['id']:<3} | {cat_short:<30} | {exp_short:<32} | {pred_short:<32} | {r['status']:<6} |")

    print("-" * len(header))
    print(f"\nAccuracy: {accuracy:.2f}% ({passed} Passed, {failed} Failed)")
    print(f"Total Execution Time: {total_time:.2f}s")
    print("=" * 80)


if __name__ == "__main__":
    run_benchmark()
