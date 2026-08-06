from app.application.analytics_service import (
    AnalyticsService,
)


print("=" * 70)
print("FACTORYMIND AI - ANALYTICS SERVICE REPORT")
print("=" * 70)

print("\nCARREGANDO DATASET")

service = AnalyticsService(
    dataset_path="data/raw/banner.csv"
)

dashboard = service.complete_dashboard()

overview = dashboard["overview"]

print("\nVISÃO GERAL")

print(
    f"Total de registros.......: "
    f"{overview['total_records']}"
)

print(
    f"Registros de falha.......: "
    f"{overview['fault_records']}"
)

print(
    f"Estados operacionais.....: "
    f"{overview['operational_records']}"
)

print(
    f"Tipos de falha...........: "
    f"{overview['fault_types']}"
)

print(
    f"Rótulos não mapeados.....: "
    f"{overview['unmapped_records']}"
)

print(
    f"RPM médio................: "
    f"{overview['rpm']['mean']:.2f}"
)

print(
    f"Temperatura média........: "
    f"{overview['temperature']['mean_c']:.2f} °C"
)

print(
    f"Data inicial.............: "
    f"{overview['start_date']}"
)

print(
    f"Data final...............: "
    f"{overview['end_date']}"
)

print("\nTOP 5 FALHAS")

for fault in (
    dashboard["fault_distribution"][:5]
):
    print(
        f"- {fault['fault_normalized']}: "
        f"{fault['count']} "
        f"({fault['percentage']}%)"
    )

print("\nEVENTOS AO LONGO DO TEMPO")

print(
    f"Registros agregados......: "
    f"{len(dashboard['events_over_time'])}"
)

print("\nMÉTRICAS POR CONDIÇÃO")

print(
    f"Condições analisadas.....: "
    f"{len(dashboard['metrics_by_fault'])}"
)

print("\nEVENTOS RECENTES")

for event in (
    dashboard["recent_events"][:5]
):
    print(
        f"- ID {event['id']} | "
        f"{event['fault_normalized']} | "
        f"RPM {event['rpm']} | "
        f"{event['temperature_c']} °C"
    )

print("\n" + "=" * 70)
print("ANALYTICS SERVICE CONCLUÍDO")
print("=" * 70)