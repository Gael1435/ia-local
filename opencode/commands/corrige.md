---
description: Guarda una corrección del usuario como lección (y ejemplo para reentrenar)
---

El usuario te está corrigiendo o enseñando algo. Analiza sus argumentos ($ARGUMENTS) y el contexto inmediatamente anterior y haz esto:

1. Llama a la herramienta `guardar_leccion` con **una regla breve, general y accionable** (máximo 2 frases, categoría: estilo, codigo, herramientas, honestidad, seguridad, etc.). No incluyas secretos.
2. Si se deduce un par claro de **pregunta → respuesta ideal** que ejemplifica la corrección, llama también a `guardar_correccion` con esa pregunta (la del usuario) y tu respuesta ya corregida.
3. Confirma en 2 líneas qué guardaste. La lección se aplicará desde ya en las próximas respuestas; la corrección se usará en el próximo reentrenamiento del modelo personal.
