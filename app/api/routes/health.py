from fastapi import APIRouter, Request

router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check(request: Request) -> dict:
    settings = request.app.state.settings

    return {
        "status": "healthy",
        "application": settings.app_name,
        "environment": settings.app_env,
        "version": request.app.version,
    }
