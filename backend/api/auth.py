"""Authentication FastAPI routes: register, login, logout, and current user profile."""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from backend.api.dependencies import get_auth_service, get_bearer_token, get_current_user
from backend.services.auth_service import (
    AuthError,
    AuthService,
    AuthenticatedUser,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


class RegisterRequest(BaseModel):
    """Payload for new user registration."""

    username: str = Field(..., min_length=3, max_length=40)
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=72)


class LoginRequest(BaseModel):
    """Payload for user login (accepts username or email)."""

    identifier: str = Field(..., min_length=1, max_length=254, description="Username or email address.")
    password: str = Field(..., min_length=1, max_length=72)


class UserProfileResponse(BaseModel):
    """Safe authenticated user profile."""

    user_id: str
    username: str
    email: str
    created_at: str


class AuthTokenResponse(BaseModel):
    """JWT access token response returned on register/login."""

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserProfileResponse


class LogoutResponse(BaseModel):
    """Confirmation returned on token revocation."""

    logged_out: bool = True
    message: str


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user account",
)
async def register(
    payload: RegisterRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthTokenResponse:
    try:
        result = auth_service.register_user(
            username=payload.username,
            email=payload.email,
            password=payload.password,
        )
        return AuthTokenResponse(
            access_token=result.access_token,
            token_type=result.token_type,
            expires_in=result.expires_in,
            user=UserProfileResponse(
                user_id=result.user.user_id,
                username=result.user.username,
                email=result.user.email,
                created_at=result.user.created_at,
            ),
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.http_status, detail=str(exc)) from exc


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    summary="Authenticate with username/email and password",
)
async def login(
    payload: LoginRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthTokenResponse:
    try:
        result = auth_service.authenticate_user(
            identifier=payload.identifier,
            password=payload.password,
        )
        return AuthTokenResponse(
            access_token=result.access_token,
            token_type=result.token_type,
            expires_in=result.expires_in,
            user=UserProfileResponse(
                user_id=result.user.user_id,
                username=result.user.username,
                email=result.user.email,
                created_at=result.user.created_at,
            ),
        )
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.http_status,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


@router.post(
    "/logout",
    response_model=LogoutResponse,
    summary="Revoke the current JWT access token",
)
async def logout(
    token: str = Depends(get_bearer_token),
    auth_service: AuthService = Depends(get_auth_service),
) -> LogoutResponse:
    try:
        auth_service.revoke_token(token)
        return LogoutResponse(logged_out=True, message="Successfully logged out.")
    except AuthError as exc:
        raise HTTPException(
            status_code=exc.http_status,
            detail=str(exc),
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


@router.get(
    "/me",
    response_model=UserProfileResponse,
    summary="Get the currently authenticated user profile",
)
async def me(
    current_user: AuthenticatedUser = Depends(get_current_user),
) -> UserProfileResponse:
    return UserProfileResponse(
        user_id=current_user.user_id,
        username=current_user.username,
        email=current_user.email,
        created_at=current_user.created_at,
    )
