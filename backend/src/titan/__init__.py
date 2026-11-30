"""TITAN — a visual scientific compiler for the MD toolkit pipeline.

The package is layered:

    domain/       pure data models, no I/O
    environment/  discovery and isolation of MD toolkit installations
    adapters/     subprocess execution and MD toolkit tool wrappers
    tleap/        typed intermediate representation and code generation
    application/  services that orchestrate the pipeline
"""

__version__ = "0.1.0"
