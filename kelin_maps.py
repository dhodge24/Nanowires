"""
Created on Fri Feb 19 14:21:54 2021

Generate forward Abel projections of density maps from simulated LCLS
void collapse experiments. Rad-hydro density map inputs are from
David Montgomery (P-4).

This script treats the plasma as multiple materials.


Essentially the Henke tables are calculating delta and beta from the atomic scattering factors f1 and f2 using:
delta = f1 * rho_lookup * N_A * r_e * lambda^2 / (2 * pi * M_a)
beta = f2 * rho_lookup * N_A * r_e * lambda^2 / (2 * pi * M_a)

So I think the equation becomes
phi = (2 * pi / lambda) * delta * T(x,z) * rho(x,z) / rho_lookup
mu = (2 * pi / lambda) * beta * T(x,z) * rho(x,z) / rho_lookup

Since T(x,z) = rho_areal(x,z) / rho(x,z) this reduces to:

phi = (2 * pi / lambda) * delta * rho_areal(x,z) / rho_lookup
mu = (2 * pi / lambda) * beta * rho_areal(x,z) / rho_lookup


We calculate these phase and attenuation maps for each material (after it
has been Abel forward projected to produce an areal density map) and then
the phase and attenuation maps simply sum together to form the total
phase and attenuation maps. This is the same as treating the input
electric field into one material as the attenuated/phase shifted output
from the other material.


@author: Pawel M. Kozlowski
"""

# python modules
import abel
import numpy as np
import pandas as pd
from scipy.interpolate import interp2d, RectBivariateSpline
import matplotlib.pyplot as plt
import h5py as h5



def loadSim(filePath):
    r"""
    Loads rad-hydro simulation data from David Montgomery's xRage
    simulations.

    filePath : str
        Full path to HDF5 file containing density data.
    """
    with h5.File(filePath, 'r') as f:
        keys = list(f.keys())
        densityMap = f['data'][...]
        xSimData = f['x'][...]
        ySimData = f['y'][...]
    return densityMap, xSimData, ySimData, keys


def mirrorImg(img, x):
    r"""
    Given a right-hand side half of an image (positive radial values),
    mirrors the image to create a radially symmetric image. This is useful
    for preparing an Abel transformation

    img : numpy.ndarray
        2D image array.

    x : numpy.ndarray
        1D radial coordinates. Positive valued, and excluding zero.
    """
    # flip image to negative radial values
    flipOrig = np.fliplr(img)
    # combine original and flipped images
    mirrored = np.hstack((flipOrig, img))
    # generate negative radial coordinates and combine with positive radial
    # coordinates to form new radial axis
    xMirrd = np.hstack((-1 * x[::-1], x))
    return mirrored, xMirrd


# %% Simulation files

simsDir = "/Users/danielhodge/Library/CloudStorage/Box-Box/xpci_void/sims/1/"
saveDir = "/Users/danielhodge/Library/CloudStorage/Box-Box/xpci_void/out/2/"
saveFlag = True

# Files describing fraction of materials. This is used to recover the mass density of the specified material.

# times in ns and corresponding file names
densityFilesDict = {39.0: 'glass2p65/void-col-h1002rho003900',
                    40.0: 'glass2p65/void-col-h1002rho004000',
                    41.0: 'glass2p65/void-col-h1002rho004100',
                    42.0: 'glass2p65/void-col-h1002rho004200'
                    }

# Ablator -- Kapton ablator with composition C22 H10 N2 O5
fraction2FilesDict = {39.0: 'glass2p65/void-col-h1014c02003900',
                      40.0: 'glass2p65/void-col-h1014c02004000',
                      41.0: 'glass2p65/void-col-h1014c02004100',
                      42.0: 'glass2p65/void-col-h1014c02004200'
                      }

# This is SU-8 epoxy
fraction4FilesDict = {39.0: 'glass2p65/void-col-h1016c04003900',
                      40.0: 'glass2p65/void-col-h1016c04004000',
                      41.0: 'glass2p65/void-col-h1016c04004100',
                      42.0: 'glass2p65/void-col-h1016c04004200'
                      }

# This is SiO2 shell
fraction5FilesDict = {39.0: 'glass2p65/void-col-h1017c05003900',
                      40.0: 'glass2p65/void-col-h1017c05004000',
                      41.0: 'glass2p65/void-col-h1017c05004100',
                      42.0: 'glass2p65/void-col-h1017c05004200'
                      }

for i in range(4):
    # selecting a particular time step to load density and material fractions
    timeIdx = i
    times = list(densityFilesDict.keys())
    time = times[timeIdx]

    fileDensityImg = densityFilesDict[time]
    fileDensityPath = simsDir + fileDensityImg

    fileFrac2Img = fraction2FilesDict[time]
    fileFrac2Path = simsDir + fileFrac2Img

    fileFrac4Img = fraction4FilesDict[time]
    fileFrac4Path = simsDir + fileFrac4Img

    fileFrac5Img = fraction5FilesDict[time]
    fileFrac5Path = simsDir + fileFrac5Img

    # Loading simulation data
    densityMap, xSimData, ySimData, keys = loadSim(filePath=fileDensityPath)
    frac2Map, xSimData2, ySimData2, keys2 = loadSim(filePath=fileFrac2Path)
    frac4Map, xSimData4, ySimData4, keys4 = loadSim(filePath=fileFrac4Path)
    frac5Map, xSimData5, ySimData5, keys5 = loadSim(filePath=fileFrac5Path)

    # extracting density maps specific to each material by using the overall
    # density and the material fraction maps.
    # densityMapAblator = densityMap * frac2Map
    densityMapEpoxy = densityMap * (frac4Map + frac2Map)
    densityMapSilica = densityMap * frac5Map

    # %% opacity values for SU-8 and SiO2 at different photon energies

    import astropy.units as u

    # PCI probe photon energies in keV
    photonEnergies = np.array([18]) * u.keV
    # converting photon energies in keV to wavelengths in cm
    wavelengths = photonEnergies.to(u.cm, equivalencies=u.spectral()).value

    # # SU-8 is C87 H118 O16
    # epoxyComposition = {'C': 87,
    #                     'H': 118,
    #                     'O': 16}
    #
    # # silica is SiO2
    # silicaComposition = {'Si': 1,
    #                      'O': 2}

    # lookup refractive indices delta and beta for epoxy and silica in Henke
    # CXRO tables https://henke.lbl.gov/optical_constants/getdb2.html

    # epoxy at 1.2 g/cc density. Refractive index saved as (delta, beta) tuple.
    # composition C87 H118 O16
    epoxyDensityLookup = 1.2  # g/cc
    epoxyRefrIndices = {8: (4.22454605E-06, 7.84673038E-09),
                        8.2: (4.0204086E-06, 7.09273218E-09),
                        9: (6.10971392E-06, 8.87505891E-09),
                        16: (1.05349852E-06, 5.23986354E-10),
                        18: (8.32221474E-07, 3.53186008E-10),
                        24: (4.67954038E-07, 1.56729255E-10)}

    # silica at 2.2 g/cc density. Refractive index saved as (delta, beta) tuple.
    # composition SiO2
    silicaDensityLookup = 2.2  # g/cc
    silicaRefrIndices = {8: (7.21225524E-06, 9.45756256E-08),
                         8.2: (6.86200519E-06, 8.57948237E-08),
                         9: (5.68284486E-06, 5.92769709E-08),
                         16: (1.78878975E-06, 6.06715389E-09),
                         18: (1.41223461E-06, 3.81504783E-09),
                         24: (7.93199433E-07, 1.25793087E-09)}

    # # %% plotting raw simulation density map
    # plt.imshow(densityMap)
    # cbar = plt.colorbar()
    # cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    # plt.title(f'Raw @ t = {time:.1f} ns')
    # plt.xlabel('Pixels')
    # plt.ylabel('Pixels')
    # plt.show()
    #
    # plt.imshow(densityMapEpoxy)
    # cbar = plt.colorbar()
    # cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    # plt.title(f'SU-8 epoxy @ t = {time:.1f} ns')
    # plt.xlabel('Pixels')
    # plt.ylabel('Pixels')
    # plt.show()
    #
    # plt.imshow(densityMapSilica)
    # cbar = plt.colorbar()
    # cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    # plt.title(f'SiO2 shell @ t = {time:.1f} ns')
    # plt.xlabel('Pixels')
    # plt.ylabel('Pixels')
    # plt.show()

    # %% Dealing with unevenly spaced data

    # extracting spacing along each axis
    xDiff = np.diff(xSimData)
    yDiff = np.diff(ySimData)

    # getting the smallest amount of spacing in case we need to re-interpolate
    # data onto linear axes
    # xDiffMin = np.min(xDiff)
    # yDiffMin = np.min(yDiff)
    # print(xDiffMin)
    # print(yDiffMin)

    # setting step sizes for new interpolated axes such that we don't lose
    # resolution. These are the smallest step sizes found across all simulation
    # files.
    interpXStep = 9.998679e-06
    interpYStep = 9.9996105e-06

    # spatial extents in nm
    extent = np.array([np.min(xSimData), np.max(xSimData), np.min(ySimData), np.max(ySimData)])
    # converting spatial extent into um for plotting
    extentum = 1e4 * extent

    xDataInterp = np.arange(start=extent[0],
                            stop=extent[1],
                            step=interpXStep)
    yDataInterp = np.arange(start=extent[2],
                            stop=extent[3],
                            step=interpYStep)

    # 2D interpolation of epoxy density map onto new axes
    interpDensityEpoxyFunc = RectBivariateSpline(x=xSimData,
                                      y=ySimData,
                                      z=densityMapEpoxy)

    densityMapEpoxyInterp = interpDensityEpoxyFunc(xDataInterp, yDataInterp)

    # 2D interpolation of silica density map onto new axes
    interpDensitySilicaFunc = RectBivariateSpline(x=xSimData,
                                       y=ySimData,
                                       z=densityMapSilica)

    densityMapSilicaInterp = interpDensitySilicaFunc(xDataInterp, yDataInterp)

    # %% plotting interpolated density map
    '''
    plt.imshow(densityMapEpoxyInterp, extent=extentum)
    cbar = plt.colorbar()
    cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    plt.title(f'Epoxy Interpolated @ t = {time:.1f} ns')
    plt.xlabel(r'Radial ($\rm \mu m$)')
    plt.ylabel(r'Axial ($\rm \mu m$)')
    plt.show()

    # cropped plot
    plt.imshow(densityMapEpoxyInterp, extent=extentum)
    cbar = plt.colorbar()
    cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    plt.title(f'Epoxy Interpolated @ t = {time:.1f} ns')
    plt.xlim((0, 120))
    plt.ylim((20, 140))
    plt.xlabel(r'Radial ($\rm \mu m$)')
    plt.ylabel(r'Axial ($\rm \mu m$)')
    plt.show()

    plt.imshow(densityMapSilicaInterp, extent=extentum)
    cbar = plt.colorbar()
    cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    plt.title(f'Silica Interpolated @ t = {time:.1f} ns')
    plt.xlabel(r'Radial ($\rm \mu m$)')
    plt.ylabel(r'Axial ($\rm \mu m$)')
    plt.show()

    # cropped plot
    plt.imshow(densityMapSilicaInterp, extent=extentum)
    cbar = plt.colorbar()
    cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    plt.title(f'Silica Interpolated @ t = {time:.1f} ns')
    plt.xlim((0, 120))
    plt.ylim((20, 140))
    plt.xlabel(r'Radial ($\rm \mu m$)')
    plt.ylabel(r'Axial ($\rm \mu m$)')
    plt.show()
    '''

    # %% Cropping radially to omit sharp artifacts in the simulations

    # select which pixels to crop at radially. These values correspond to the
    # pixels values within the interpolated image.
    radialMinPx = 0
    radialMaxPx = 1290

    # crop the density maps
    densityMapCrop = densityMap[:, radialMinPx:radialMaxPx]  # for mirror
    densityMapEpoxyInterpCrop = densityMapEpoxyInterp[:, radialMinPx:radialMaxPx]
    densityMapSilicaInterpCrop = densityMapSilicaInterp[:, radialMinPx:radialMaxPx]

    # adjust the extent and xData ranges
    xDataInterpCrop = xDataInterp[radialMinPx:radialMaxPx]

    extentumCrop = extentum.copy()
    extentumCrop[0] = radialMinPx * (extentum[1] - extentum[0]) / np.shape(densityMapEpoxyInterp)[1]
    extentumCrop[1] = radialMaxPx * (extentum[1] - extentum[0]) / np.shape(densityMapEpoxyInterp)[1]

    '''
    plt.imshow(densityMapEpoxyInterpCrop, extent=extentumCrop)
    cbar = plt.colorbar()
    cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    plt.title(f'Epoxy Interpolated @ t = {time:.1f} ns')
    plt.xlabel(r'Radial ($\rm \mu m$)')
    plt.ylabel(r'Axial ($\rm \mu m$)')
    plt.show()


    plt.imshow(densityMapSilicaInterpCrop, extent=extentumCrop)
    cbar = plt.colorbar()
    cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    plt.title(f'Silica Interpolated @ t = {time:.1f} ns')
    plt.xlabel(r'Radial ($\rm \mu m$)')
    plt.ylabel(r'Axial ($\rm \mu m$)')
    plt.show()
    '''

    # %% Mirroring the density maps to negative radial values

    # mirror interpolated density map epoxy
    densityEpoxyInterpMirrd, xInterpMirrd = mirrorImg(img=densityMapEpoxyInterpCrop,
                                                      x=xDataInterpCrop)
    # include negative radial values in extent
    extentumMirrd = extentumCrop.copy()
    extentumMirrd[0] = -1 * extentumCrop[1]

    '''
    plt.imshow(densityEpoxyInterpMirrd, extent=extentumMirrd)
    cbar = plt.colorbar()
    cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    plt.title(f'Epoxy Interp Mirrored @ t = {time:.1f} ns')
    plt.xlim((-60, 60))
    plt.ylim((20, 140))
    plt.xlabel(r'Radial ($\rm \mu m$)')
    plt.ylabel(r'Axial ($\rm \mu m$)')
    plt.show()
    '''

    # mirror interpolated density map Silica
    densitySilicaInterpMirrd, xInterpMirrd = mirrorImg(img=densityMapSilicaInterpCrop,
                                                       x=xDataInterpCrop)
    # include negative radial values in extent
    extentumMirrd = extentumCrop.copy()
    extentumMirrd[0] = -1 * extentumCrop[1]

    '''
    plt.imshow(densitySilicaInterpMirrd, extent=extentumMirrd)
    cbar = plt.colorbar()
    cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    plt.title(f'Silica Interp Mirrored @ t = {time:.1f} ns')
    plt.xlim((-60, 60))
    plt.ylim((20, 140))
    plt.xlabel(r'Radial ($\rm \mu m$)')
    plt.ylabel(r'Axial ($\rm \mu m$)')
    plt.show()
    '''

    # %% Forward Abel transform

    # in units of px * g / cm^3
    forward_abel_epoxy = abel.Transform(densityEpoxyInterpMirrd,
                                        direction='forward',
                                        method='hansenlaw').transform

    forward_abel_silica = abel.Transform(densitySilicaInterpMirrd,
                                         direction='forward',
                                         method='hansenlaw').transform

    # conversion factor for getting the correct units after the Abel transform
    umPerPx = interpXStep * 1e4
    cmPerPx = umPerPx * 1e2 / 1e6

    # converting units to get from Abel transfrom in units of px * g / cm^3
    # to areal density in units of g / cm^2
    areal_density_eopxy = forward_abel_epoxy * cmPerPx
    areal_density_silica = forward_abel_silica * cmPerPx

    ########################
    # mirrored raw density #
    ########################
    # mirror interpolated density map epoxy
    densityMirrd, xInterpMirrd = mirrorImg(img=densityMapCrop,
                                           x=xDataInterpCrop)
    # include negative radial values in extent
    extentumMirrd = extentumCrop.copy()
    extentumMirrd[0] = -1 * extentumCrop[1]

    # plt.imshow(densityMirrd)
    # cbar = plt.colorbar()
    # cbar.set_label(r'Mass Density ($\rm g / cm^3$)')
    # plt.title(f'Raw @ t = {time:.1f} ns')
    # plt.xlabel('Pixels')
    # plt.ylabel('Pixels')
    # plt.show()

    # %% plotting forward abel transformed simulation data

    # plot epoxy
    # fig, axs = plt.subplots(2, 1, figsize=(10, 10))
    # im1 = axs[0].imshow(areal_density_eopxy,
    #                     clim=(0, np.max(areal_density_eopxy) * 0.8),
    #                     origin='upper',
    #                     extent=extentumMirrd)
    # im2 = axs[1].imshow(densityEpoxyInterpMirrd,
    #                     clim=(0, np.max(densityEpoxyInterpMirrd) * 1.0),
    #                     origin='upper',
    #                     extent=extentumMirrd)
    # # colorbars
    # cbar1 = fig.colorbar(im1, ax=axs[0])
    # cbar1.set_label(r'Areal Mass Density ($\rm g / cm^2$)')
    # cbar2 = fig.colorbar(im2, ax=axs[1])
    # cbar2.set_label(r'Mass Density ($\rm g / cm^3$)')
    # # labels
    # axs[0].set_title(f'Epoxy Forward Abel @ t = {time:.1f} ns')
    # axs[1].set_title(f'Epoxy Original @ t = {time:.1f} ns')
    # axs[0].set_xlabel(r'Radial ($\rm \mu m$)')
    # axs[0].set_ylabel(r'Axial ($\rm \mu m$)')
    # axs[1].set_xlabel(r'Radial ($\rm \mu m$)')
    # axs[1].set_ylabel(r'Axial ($\rm \mu m$)')
    # # cropping
    # axs[0].set_xlim((-60, 60))
    # axs[0].set_ylim((20, 140))
    # axs[1].set_xlim((-60, 60))
    # axs[1].set_ylim((20, 140))
    #
    # plt.tight_layout()
    # plt.show()

    # plot silica
    # fig, axs = plt.subplots(2, 1, figsize=(10, 10))
    # im1 = axs[0].imshow(areal_density_silica,
    #                     clim=(0, np.max(areal_density_silica) * 0.8),
    #                     origin='upper',
    #                     extent=extentumMirrd)
    # im2 = axs[1].imshow(densitySilicaInterpMirrd,
    #                     clim=(0, np.max(densitySilicaInterpMirrd) * 1.0),
    #                     origin='upper',
    #                     extent=extentumMirrd)
    # # colorbars
    # cbar1 = fig.colorbar(im1, ax=axs[0])
    # cbar1.set_label(r'Areal Mass Density ($\rm g / cm^2$)')
    # cbar2 = fig.colorbar(im2, ax=axs[1])
    # cbar2.set_label(r'Mass Density ($\rm g / cm^3$)')
    # # labels
    # axs[0].set_title(f'Silica Forward Abel @ t = {time:.1f} ns')
    # axs[1].set_title(f'Silica Original @ t = {time:.1f} ns')
    # axs[0].set_xlabel(r'Radial ($\rm \mu m$)')
    # axs[0].set_ylabel(r'Axial ($\rm \mu m$)')
    # axs[1].set_xlabel(r'Radial ($\rm \mu m$)')
    # axs[1].set_ylabel(r'Axial ($\rm \mu m$)')
    # # cropping
    # axs[0].set_xlim((-60, 60))
    # axs[0].set_ylim((20, 140))
    # axs[1].set_xlim((-60, 60))
    # axs[1].set_ylim((20, 140))
    #
    # plt.tight_layout()
    # plt.show()

    # %% cut the image to just positive radial values
    cutIdx = int(np.shape(areal_density_eopxy)[1] / 2)
    areal_density_epoxy_cut = areal_density_eopxy[:, cutIdx:]
    areal_density_silica_cut = areal_density_silica[:, cutIdx:]

    # %% Plot areal density with just positive radial values and save as .png

    # # epoxy
    # plt.imshow(areal_density_epoxy_cut, extent=extentumCrop, vmin=0, vmax=0.08)
    # cbar = plt.colorbar()
    # cbar.set_label(r'Areal Mass Density ($\rm g / cm^2$)')
    # plt.title(f'Epoxy Forward Abel @ t = {time:.1f} ns')
    # plt.xlim((0, 120))
    # plt.ylim((20, 140))
    # plt.xlabel(r'Radial ($\rm \mu m$)')
    # plt.ylabel(r'Axial ($\rm \mu m$)')
    # if saveFlag:
    #     timeStr = int(time * 10)
    #     savePng = saveDir + f'rho_areal_epoxy_{timeStr}.png'
    #     plt.savefig(savePng, dpi=600, bbox_inches='tight')
    # plt.show()
    #
    # # silica
    # plt.imshow(areal_density_silica_cut, extent=extentumCrop, vmin=0, vmax=0.08)
    # cbar = plt.colorbar()
    # cbar.set_label(r'Areal Mass Density ($\rm g / cm^2$)')
    # plt.title(f'Silica Forward Abel @ t = {time:.1f} ns')
    # plt.xlim((0, 120))
    # plt.ylim((20, 140))
    # plt.xlabel(r'Radial ($\rm \mu m$)')
    # plt.ylabel(r'Axial ($\rm \mu m$)')
    # if saveFlag:
    #     timeStr = int(time * 10)
    #     savePng = saveDir + f'rho_areal_silica_{timeStr}.png'
    #     plt.savefig(savePng, dpi=600, bbox_inches='tight')
    # plt.show()

    # # areal density
    # plt.imshow(areal_density_silica_cut + areal_density_epoxy_cut, extent=extentumCrop, vmin=0, vmax=0.08)
    # cbar = plt.colorbar()
    # cbar.set_label(r'Areal Mass Density ($\rm g / cm^2$)')
    # plt.title(f'Forward Abel @ t = {time:.1f} ns')
    # plt.xlim((0, 120))
    # plt.ylim((20, 140))
    # plt.xlabel(r'Radial ($\rm \mu m$)')
    # plt.ylabel(r'Axial ($\rm \mu m$)')
    # if saveFlag:
    #     timeStr = int(time * 10)
    #     savePng = saveDir + f'rho_areal_{timeStr}.png'
    #     plt.savefig(savePng, dpi=600, bbox_inches='tight')
    # plt.show()

    # %% Combine density maps of Epoxy and Silica with corresponding
    # real and imaginary components of refractive indices for the materials
    # and produce maps of phase (phi) and attenuation (mu)

    totalPhaseAttenMaps = {}
    for idx, wavelength in enumerate(wavelengths):
        photonEnergy = photonEnergies[idx].value
        # lookup refractive indices
        deltaEpoxy, betaEpoxy = epoxyRefrIndices[photonEnergy]
        deltaSilica, betaSilica = silicaRefrIndices[photonEnergy]
        # produce phase and attenuation maps for each material. We need to
        # scale divide out the lookup density used for getting the refractive
        # indices in the Henke tables and replace it with the actual density
        # map.
        waveVec = (2 * np.pi / wavelength)
        phaseEpoxy = waveVec * deltaEpoxy * areal_density_epoxy_cut / epoxyDensityLookup
        phaseSilica = waveVec * deltaSilica * areal_density_silica_cut / silicaDensityLookup
        attenuationEpoxy = waveVec * betaEpoxy * areal_density_epoxy_cut / epoxyDensityLookup
        attenuationSilica = waveVec * betaSilica * areal_density_silica_cut / silicaDensityLookup
        # adding maps together to form total phase and total attenuation
        # maps.
        phaseTotal = phaseEpoxy + phaseSilica
        attenuationTotal = attenuationEpoxy + attenuationSilica
        # Saving maps to dict
        totalPhaseAttenMaps[photonEnergy] = (phaseTotal, attenuationTotal)

    # %% saving plots to png files and phase/attenuation maps to hdf5 files.

    for photonEnergy in photonEnergies.value:
        phase, attenuation = totalPhaseAttenMaps[photonEnergy]

        # # plot phase map
        # plt.imshow(phase, extent=extentumCrop)
        # cbar = plt.colorbar()
        # cbar.set_label(r'Phase (dimensionless)')
        # plt.title(f'Total Phase @ {photonEnergy} keV @ t = {time:.1f} ns')
        # plt.xlim((0, 120))
        # plt.ylim((20, 140))
        # plt.xlabel(r'Radial ($\rm \mu m$)')
        # plt.ylabel(r'Axial ($\rm \mu m$)')
        # if saveFlag:
        #     timeStr = int(time * 10)
        #     savePng = saveDir + f'phase_phi_{photonEnergy}_keV_{timeStr}.png'
        #     plt.savefig(savePng, dpi=600, bbox_inches='tight')
        # plt.show()

        # # plot attenuation map
        # plt.imshow(attenuation, extent=extentumCrop)
        # cbar = plt.colorbar()
        # cbar.set_label(r'Attenuation (dimensionless)')
        # plt.title(f'Total Attenuation @ {photonEnergy} keV @ t = {time:.1f} ns')
        # plt.xlim((0, 120))
        # plt.ylim((20, 140))
        # plt.xlabel(r'Radial ($\rm \mu m$)')
        # plt.ylabel(r'Axial ($\rm \mu m$)')
        # if saveFlag:
        #     timeStr = int(time * 10)
        #     savePng = saveDir + f'attenuation_mu_{photonEnergy}_keV_{timeStr}.png'
        #     plt.savefig(savePng, dpi=600, bbox_inches='tight')
        # plt.show()

        # save phase
        if saveFlag:
            saveHdf = saveDir + f'void-col-phase-attenuation-{photonEnergy}-keV' + fileDensityImg[-6:] + '.h5'
            with h5.File(saveHdf, "w") as f:
                # save phase
                dset_phase = f.create_dataset("phase", data=phase, dtype='<f4')
                dset_phase.attrs['units'] = 'phi (dimensionless)'
                # save attenuation
                dset_atten = f.create_dataset("attenuation", data=attenuation, dtype='<f4')
                dset_atten.attrs['units'] = 'mu (dimensionless)'
                # save coordinate system
                dset_x = f.create_dataset("x", data=xDataInterpCrop, dtype='<f4')
                dset_x.attrs['units'] = 'cm'
                dset_y = f.create_dataset("y", data=yDataInterp, dtype='<f4')
                dset_y.attrs['units'] = 'cm'
                # save photon energy
                dset_phot = f.create_dataset("photon energy", data=photonEnergy, dtype='<f4')
                dset_phot.attrs['units'] = 'keV'

# %% save the data back into an hdf5 file with the same formatting
# as the original input file.


# if saveFlag:
#    saveHdf = saveDir + fileDensityImg[:-6] + '-areal' + fileDensityImg[-6:] + '.h5'
#    with h5.File(saveHdf, "w") as f:
#        dset_data = f.create_dataset("data", data=areal_densityCut, dtype='<f4')
#        dset_data.attrs['units'] = 'g/cm^2'
#        dset_x = f.create_dataset("x", data=xDataInterp, dtype='<f4')
#        dset_x.attrs['units'] = 'cm'
#        dset_y = f.create_dataset("y", data=yDataInterp, dtype='<f4')
#        dset_y.attrs['units'] = 'cm'


# %% reading generated hdf5 file to check that contents are correctly structured

# with h5.File(saveHdf, "r") as f:
#    for stuff in f:
#        print(stuff)
#    dd = f['data'][...]
#    xx = f['x'][...]
#    yy = f['y'][...]