# Importers

`duxx_ai.importers` converts external workflow definitions into Duxx AI
code. `N8nImporter` reads n8n workflow JSON; `workflow_codegen`
generates Python source for the converted graph.

!!! warning "Experimental"
    `importers` is **Experimental**. Not every n8n node type has a
    mapping.

Guide: [Workflow importers](../guides/importers.md).

::: duxx_ai.importers.n8n
    options:
      show_root_full_path: true

::: duxx_ai.importers.workflow_codegen
    options:
      show_root_full_path: true
