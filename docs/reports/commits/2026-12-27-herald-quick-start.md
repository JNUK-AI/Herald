# Herald quick start and ship artwork

## Executive Summary

The README now takes readers from a local build to their first chat request. It documents four HTTP endpoints and links to the HMS Herald artwork. All eight shell examples passed syntax checks, and the example request contains valid JSON.

## Architecture and behaviour

The build instructions locate the shared libraries in the neighbouring VictoriOS checkout. Readers can supply a different library path during configuration. The first request uses the loopback interface. A separate recipe covers network access and authentication.

```mermaid
flowchart LR
    A[VictoriOS libraries] --> B[CMake build]
    B --> C[Herald server]
    D[Local model] --> C
    E[Local client] -->|Chat request| C
    C -->|Model reply| E
```

The README uses a relative path to the ship image. A checkout therefore contains both the guide and its illustration. The server does not load the image.

## Mathematical analysis

The image decoder reported a width of 1,112 pixels and a height of 896 pixels. The exact aspect ratio provides a check for future resizes.

$$
r = \frac{1112}{896} = \frac{139}{112}.
$$

## Quantitative findings

The quick start contains three shell examples. Four more cover long contexts, reasoning, speculative decoding and authenticated access. The final example runs the test suite.

```mermaid
xychart-beta
    title "Shell examples by section"
    x-axis ["Quick start", "Recipes", "Verification"]
    y-axis "Examples" 0 --> 4
    bar [3, 4, 1]
```

## Verification evidence

The local links to the ship image and the architecture guide resolve from the repository root. ImageMagick identified a WebP file of 118,740 bytes. Bash parsed all eight examples with the `-n` option. The Python JSON decoder parsed the request body and returned one user message.

## Risks and limitations

Syntax checks leave model loading and network access untested. Readers must supply their own model path and replace the example key before exposing the service. The change affects documentation only. The protocol, formal models and executable remain unchanged.
