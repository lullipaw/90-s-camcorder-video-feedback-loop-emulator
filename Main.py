import pygame
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter
import cv2

screenx, screeny = 1920, 1080
resx, resy = 384, 216
midx, midy = resx / 2, resy / 2

worldspacetype = 7
camerastringdensity = 4

camera = np.random.rand(resx, resy, 3)

def createworldspace():
    worldspace = np.zeros((resx, resy, 2))
    for x in range(resx):
        for y in range(resy):
            worldspace[x, y] = [x, y]
    return worldspace
worldspace = createworldspace()


@njit(fastmath=True, parallel=True)
def worldspacemath(worldspace, transform, mx, my):
    newworldspace = worldspace + 0
    if (transform == 1):
        for x in prange(resx):
            for y in prange(resy):
                newworldspace[x, y, 0] = (newworldspace[x, y, 0] - midx) * 1.02 + midx
                newworldspace[x, y, 1] = (newworldspace[x, y, 1] - midy) * (1 + newworldspace[x, y, 1] / resy / 49) + midy
    if (transform == 2):
        for x in prange(resx):
            for y in prange(resy):
                newworldspace[x, y, 0] = (newworldspace[x, y, 0] - midx) * 1.02 + midx
                newworldspace[x, y, 1] = (newworldspace[x, y, 1] - midy) * 1.02 + midy
    if (transform == 3): #mouse
        for x in prange(resx):
            for y in prange(resy):
                newworldspace[x, y, 0] = (x - mx) * 1.01 + mx
                newworldspace[x, y, 1] = (y - my) * 1.01 + my
    if (transform == 4): #rotated
        for x in prange(resx):
            for y in prange(resy):
                newworldspace[x, y, 0] = midx + (newworldspace[x, y, 0]-midx)*np.cos(0.01) - (newworldspace[x, y, 1]-midy)*np.sin(0.01);
                newworldspace[x, y, 1] = midy + (newworldspace[x, y, 0]-midx)*np.sin(0.01) + (newworldspace[x, y, 1]-midy)*np.cos(0.01);
                newworldspace[x, y, 0] = (newworldspace[x, y, 0] - midx) * 1.01 + midx
                newworldspace[x, y, 1] = (newworldspace[x, y, 1] - midy) * 1.01 + midy
    if (transform == 5): #curved screen
        for x in prange(resx):
            for y in prange(resy):
                dx = x - midx
                dy = y - midy
                distance = (dx * dx + dy * dy) ** 0.25
                distance = 1 / (distance + 8) - 0.04 + 1
                newworldspace[x, y, 0] = (newworldspace[x, y, 0] - midx) * distance + midx
                newworldspace[x, y, 1] = (newworldspace[x, y, 1] - midy) * distance + midy
    if (transform == 6):
        for x in prange(resx):
            for y in prange(resy):
                dx = x - mx
                dy = y - my
                distance = (dx * dx + dy * dy) ** 0.25
                distance = 1 / (distance + 9) - 0.042 + 1
                newworldspace[x, y, 0] = (newworldspace[x, y, 0] - mx) * distance + mx
                newworldspace[x, y, 1] = (newworldspace[x, y, 1] - my) * distance + my
    if (transform == 7):
        for x in prange(resx):
            for y in prange(resy):
                dx = x - mx
                dy = y - my
                distance = (dx * dx + dy * dy) ** 0.25
                distance = 1 / (distance + 9) - 0.038 + 1
                newworldspace[x, y, 0] = (newworldspace[x, y, 0] - mx) * distance + mx
                newworldspace[x, y, 1] = (newworldspace[x, y, 1] - my) * distance + my
    return newworldspace


@njit(fastmath=True, parallel=True)
def cameramath(camera, worldspace, newworldspace, mathrange):
    newcamera = np.zeros((resx, resy, 3))
    for x in prange(mathrange, resx - mathrange):
        for y in prange(mathrange, resy - mathrange):
            pixelcounter = 0
            for x2 in range(x - mathrange, x + mathrange):
                for y2 in range(y - mathrange, y + mathrange):
                    dx = worldspace[x, y, 0] - newworldspace[x2, y2, 0]
                    dy = worldspace[x, y, 1] - newworldspace[x2, y2, 1]
                    distance = (dx * dx + dy * dy) ** 0.5
                    if (distance < 1.8):
                        newcamera[x, y] += camera[x2, y2]
                        pixelcounter += 1
            if (pixelcounter > 0):
                newcamera[x, y] /= pixelcounter
    return newcamera


@njit(fastmath=True, parallel=False)
def fastcameramath(camera, newworldspace, mathrange):
    newcamera = np.zeros((resx, resy, 3))
    for x in prange(mathrange, resx - mathrange):
        for y in prange(mathrange, resy - mathrange):
            pixelcounter = 0
            for x2 in range(x - mathrange, x + mathrange):
                for y2 in range(y - mathrange, y + mathrange):
                    dx = x - newworldspace[x2, y2, 0]
                    dy = y - newworldspace[x2, y2, 1]
                    distance = (dx * dx + dy * dy) ** 0.5
                    if (distance < 1.8):
                        newcamera[x, y] += camera[x2, y2]
                        pixelcounter += 1
            if (pixelcounter > 0):
                newcamera[x, y] /= pixelcounter
    return newcamera

@njit(fastmath=True, parallel=False)
def sharpen(c):
    newcamera = np.zeros((resx, resy, 3))
    for x in prange(1, resx - 1):
        for y in prange(1, resy - 1):
            newcamera[x, y] = 9 * c[x,y] - c[x+1, y+1] - c[x+1, y] - c[x+1, y-1] - c[x, y+1] - c[x, y-1] - c[x-1, y+1] - c[x-1, y] - c[x-1, y-1]
    return newcamera

@njit(fastmath=True, parallel=False)
def blur(c, reps):
    newcamera = np.zeros((resx, resy, 3))
    for x in prange(1, resx - 1):
        for y in prange(1, resy - 1):
            newcamera[x, y] =  (c[x,y] + c[x+1, y+1] + c[x+1, y-1] + c[x-1, y+1] + c[x-1, y-1]) / 5
    if (reps > 1):
        newcamera = blur(newcamera, reps - 1)
    return newcamera

exposure = 255
pygame.init()
screen = pygame.display.set_mode((screenx, screeny))
clock = pygame.time.Clock()
running = True
while running:
    mx, my = pygame.mouse.get_pos()
    mx, my = mx / screenx * resx, my / screeny * resy
    
    newworldspace = worldspacemath(worldspace, worldspacetype, mx, my)
    camera = cameramath(camera, worldspace, newworldspace, camerastringdensity) * 0.99 + np.random.rand(resx, resy, 3) * 0.01;

    camera = blur(camera, 1) * camera * 0.1 + camera * 0.9
    camera = sharpen(camera) * 0.2 + camera * 0.8

    min_val, max_val = np.percentile(camera, 40), np.percentile(camera, 90)


    #camera = blur(camera, 1)

    emboss4 = (-(np.sin(camera * camera * 64) + 1) / 2) ** 8
    camera = camera * 0.96 + emboss4 * 0.04
    camera = np.clip((camera - min_val) / (max_val - min_val), 0, 1)
    

    pgcamera = pygame.surfarray.make_surface(camera * 255).convert()

    pgcamera = pygame.transform.scale(pgcamera, (screenx, screeny))
    screen.blit(pgcamera, (0, 0))
    
    pygame.display.flip()
    clock.tick(60)
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
            pygame.quit()