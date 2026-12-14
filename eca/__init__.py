"""ECA — En Cinco Años.

Librería para proyectar la adopción de IA en una organización y encontrar implementaciones posibles,
usando la evidencia del proyecto (investigación científica, empresas europeas y GitHub) y, si se
quiere, la API de IA de la propia organización.

    from eca import proyectar, benchmark, oportunidades, clasificar, ClienteIA
"""
from .clasificar import clasificar, clasificar_texto
from .llm import ClienteIA
from .oportunidades import benchmark, oportunidades, posicionar, tabla_industrias
from .proyeccion import pendiente_sector, proyectar

__version__ = "0.1.0"
__all__ = ["proyectar", "pendiente_sector", "benchmark", "oportunidades", "posicionar", "tabla_industrias",
           "clasificar", "clasificar_texto", "ClienteIA"]
