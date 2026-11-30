from fastapi import APIRouter

from app.api.v1 import (
    admin,
    advisor,
    auth,
    disease,
    evaluations,
    farmers,
    files,
    schemes,
    whatsapp,
    yield_forecast,
)

api_router = APIRouter()
api_router.include_router(auth.router)
api_router.include_router(farmers.router)
api_router.include_router(disease.router)
api_router.include_router(yield_forecast.router)
api_router.include_router(advisor.router)
api_router.include_router(schemes.router)
api_router.include_router(admin.router)
api_router.include_router(evaluations.router)
api_router.include_router(files.router)
api_router.include_router(whatsapp.router)
