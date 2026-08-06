from app.rag.document_router import DocumentRouter


router = DocumentRouter()


test_faults = [
    "rolamento_inner",
    "rolamento_outer",
    "desalinhamento",
    "desbalanceamento",
    "correia",
    "polia",
    "eccentric_rotor",
    "cocked_rotor",
    "ventoinha",
    "falta_fase",
]


print("=" * 70)
print("FACTORYMIND AI - DOCUMENT ROUTER REPORT")
print("=" * 70)


for fault in test_faults:

    result = router.route(fault)

    print(f"\nFALHA: {fault}")

    print(
        f"Possui documentação....: {result.has_documentation}"
    )

    print(
        f"Mensagem................: {result.message}"
    )

    if not result.documents:

        print("Documentos..............: nenhum")

        continue

    print("Documentos:")

    for document in result.documents:

        print(
            f"- ID....................: {document.document_id}"
        )

        print(
            f"  Título................: {document.title}"
        )

        print(
            f"  Caminho...............: {document.path}"
        )

        print(
            f"  Arquivo existe........: {document.exists}"
        )

        print(
            f"  Descrição.............: {document.description}"
        )


print("\nFALHAS COM DOCUMENTAÇÃO")

for fault in router.supported_faults():

    print(f"- {fault}")


all_known_faults = [

    "rolamento_inner",
    "rolamento_outer",
    "rolamento_ball",
    "rolamento_combination",
    "eccentric_rotor",
    "cocked_rotor",
    "desbalanceamento",
    "desalinhamento",
    "ventoinha",
    "polia",
    "correia",
    "falta_fase",

]


print("\nFALHAS SEM DOCUMENTAÇÃO")


unsupported = router.unsupported_faults(
    all_known_faults
)


if unsupported:

    for fault in unsupported:

        print(f"- {fault}")

else:

    print(
        "Todas as falhas possuem documentação."
    )


print("\n" + "=" * 70)
print("DOCUMENT ROUTER CONCLUÍDO")
print("=" * 70)