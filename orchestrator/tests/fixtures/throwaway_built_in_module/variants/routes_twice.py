"""Registers its routes twice."""

from fastapi import APIRouter

MODULE_ID = "acme.routestwice"


def register(host) -> None:
    """Two routers: a module has one."""
    host.add_routes(APIRouter())
    host.add_routes(APIRouter())
