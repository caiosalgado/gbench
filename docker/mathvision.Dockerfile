# gbench-mathvision: the scorer of MATH-Vision for gbench's `mathvision` suite,
# built LOCALLY (never pulled).
#
# The authors' scorer (github.com/mathllm/MATH-V at
# 96ba562222af7a3206b6c3cdd0cd63df1e963971) reads an answer with latex2sympy2,
# whose parser needs antlr 4.7. gbench's environment has antlr 4.13 for
# math_verify. The scorer also runs `eval` on what the parser returns, so it
# has to stay away from the host. gbench starts the container without network,
# with a read-only file system, and streams the scorer in from its vendored copy
# (gbench/third_party/eval_suites/_mathvision_vendor).
#
# Build (context = docker; nothing is copied from it):
#   docker build -t gbench-mathvision:96ba5622 -f docker/mathvision.Dockerfile docker
FROM python:3.12-slim@sha256:78387bc3881b8273120a12ebe6c1ab22b018ccc2c9adf565ae1ac9b536e184ea

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

# latex2sympy2 1.9.1 was the latest version when the paper came out.
RUN pip install \
        latex2sympy2==1.9.1 \
        antlr4-python3-runtime==4.7.2 \
        sympy==1.13.3 \
        mpmath==1.3.0 \
        numpy==2.5.5 \
        tqdm==4.70.1 \
        fire==0.7.1 \
        termcolor==3.4.0

# Fail the build if the parser doesn't work with the installed antlr runtime.
RUN python -c "from latex2sympy2 import latex2sympy; assert str(latex2sympy(r'\frac{1}{2}')) == '1/2'"

USER 65534:65534
WORKDIR /tmp
CMD ["python", "-c", "print('gbench-mathvision: gbench streams the scorer in; see docs/evals/mathvision.md')"]
