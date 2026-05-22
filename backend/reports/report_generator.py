def generate_report(metrics):

    volume = metrics.get("tumor_volume", 0)
    edema = metrics.get("edema_volume", 0)

    report = []

    report.append("AI Diagnostic Summary")
    report.append("----------------------")

    if volume < 5000:
        report.append("Tumor volume appears relatively small.")
    elif volume < 15000:
        report.append("Tumor volume is moderate.")
    else:
        report.append("Tumor volume is significantly elevated.")

    if edema > 0:
        report.append(
            "Edema regions detected around tumor boundaries."
        )

    report.append(
        "Further clinical evaluation is recommended."
    )

    return "\n".join(report)