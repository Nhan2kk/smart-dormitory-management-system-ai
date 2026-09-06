"""Shared FastAPI dependencies such as authentication and request context."""

from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from app.bootstrap.container import Container


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    if not container.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "message": "Các dịch vụ phụ thuộc chưa sẵn sàng.",
                "missing": container.missing_configuration,
            },
        )
    return container


ContainerDependency = Annotated[Container, Depends(get_container)]
