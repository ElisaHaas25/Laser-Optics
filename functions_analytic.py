import numpy as np
import scipy
from math import floor

# function returns the fraction of intensity at position x,y on the sail when the sail is at some distance for a aperture cosisting of two circles of radius b and separation a (center to center on x-axis).
# need to provide as floats: distance, wavelength, radius of circles a and separation b 
# provide as floats or arrays: x,y coordinate on screen

def intensity_fraction_two_circles(theta_x, theta_y, wavelength, a, b):  

    u = -theta_x/(wavelength)
    v = -theta_y/(wavelength)

    frac_I_two_circles = np.abs(b * scipy.special.jv(1, 2*np.pi*b*np.sqrt(u**2 + v**2))/(np.sqrt(u**2+v**2)) * 2*np.cos(np.pi*a*u))**2

    return frac_I_two_circles


# function returns the fraction of intensity at position x,y on the sail when the sail is at some distance for a aperture cosisting of four circles of radius b and separation a on x and y axis (center to center).
# need to provide as floats: distance, wavelength, radius of circles a and separation on x and y axis b 
# provide as floats or arrays: x,y coordinate on screen

def intensity_fraction_four_circles(theta_x, theta_y, wavelength, a, b):  

    u = -theta_x/(wavelength)
    v = -theta_y/(wavelength)

    frac_I_four_circles = np.abs(b * scipy.special.jv(1, 2*np.pi*b*np.sqrt(u**2 + v**2))/(np.sqrt(u**2+v**2)) * 2*(np.cos(np.pi*a*u) + np.cos(np.pi*a*v)))**2

    return frac_I_four_circles

# function returns the fraction of intensity at position x,y on the sail when the sail is at some distance for a aperture cosisting of circles at the coordinates x_circ and y_circ of radius b
# need to provide as floats: distance, wavelength, radius of circles a 
# provide as floats or arrays: x,y coordinate on screen, x_circ,y_circ coordinates of circle centers

def intensity_fraction_n_circles(theta_x, theta_y, x_circ, y_circ, wavelength, b): 

    u = -theta_x/(wavelength)
    v = -theta_y/(wavelength)

    sum_exp = 0

    for i in range(len(x_circ)): 

        sum_exp += np.exp(-2*np.pi*1j*(u*x_circ[i] + v*y_circ[i]))

    frac_I_n_circles = np.abs(b * scipy.special.jv(1, 2*np.pi*b*np.sqrt(u**2 + v**2))/(np.sqrt(u**2+v**2)) *sum_exp )**2

    return frac_I_n_circles

# function returns encircled power fraction on the sail as function of distance
# provide as array: distance
# provide as float: wavelength, diameter_sail, radius of circles b
# provide as list: x and y coordinates of centers of circles on aperture: x_circ, y_circ

def func_encircled_powerfrac(distance, wavelength, diameter_sail, x_circ, y_circ, b, Nint=1000): 

    #theta_x_inf = np.concatenate((-np.geomspace(5.,1e-10, 500),np.geomspace(1e-10, 5., 500)))*wavelength
    #theta_y_inf =  np.concatenate((-np.geomspace(5.,1e-10, 500),np.geomspace(1e-10, 5., 500)))*wavelength
    #
    #Theta_x_inf, Theta_y_inf = np.meshgrid(theta_x_inf,theta_y_inf)
    #
    #frac_I_inf = intensity_fraction_n_circles(theta_x = Theta_x_inf, 
    #                                          theta_y = Theta_y_inf,
    #                                          x_circ = x_circ, 
    #                                          y_circ = y_circ,
    #                                          wavelength = wavelength, 
    #                                          b = b) 
    
    
    x = np.linspace(-diameter_sail/2, diameter_sail/2, Nint) #np.concatenate((-np.geomspace(diameter_sail/2,1e-10, 500), np.geomspace(1e-10, diameter_sail/2, 500)))#
    y = np.linspace(-diameter_sail/2, diameter_sail/2, Nint) #np.concatenate((-np.geomspace(diameter_sail/2,1e-10, 500), np.geomspace(1e-10, diameter_sail/2, 500)))#np.linspace(-diameter_sail/2, diameter_sail/2, 1000)
    
    X,Y = np.meshgrid(x,y)

    frac_power = []
    #power_inf = []

    for i in range(len(distance)): 

        #x_inf = theta_x_inf*distance[i] 
        #y_inf = theta_y_inf*distance[i] 

        #power_inf_i = np.trapz(np.trapz(frac_I_inf, x_inf), y_inf)

        theta_x = X/distance[i]
        theta_y = Y/distance[i]

        frac_I = intensity_fraction_n_circles(theta_x = theta_x, 
                                              theta_y = theta_y,
                                              x_circ = x_circ, 
                                              y_circ = y_circ, 
                                              wavelength = wavelength, 
                                              b = b)

        # Compute boolean mask for the circle
        R = np.sqrt(X**2 + Y**2)
        mask = R <= diameter_sail/2 
        frac_I_masked = np.where(mask, frac_I, 0)
        power_fraction_i = np.trapz(np.trapz(frac_I_masked,x), y) * 1/(len(x_circ) * wavelength**2 * distance[i]**2 * np.pi*b**2)#/power_inf_i
        frac_power.append(power_fraction_i)
        #power_inf.append(power_inf_i)
    return np.array(frac_power)#, np.array(power_inf)



# Analytic result for encircled power of single aperture (airy disc)

def func_encircled_powerfrac_airy(distance, wavelength, diameter_laser, diameter_sail):
    
    alpha = diameter_sail/(2*distance)
    x = np.pi*alpha*diameter_laser/wavelength
    
    frac_P = (1 - scipy.special.j0(x)**2 - scipy.special.j1(x)**2) #(1 - scipy.special.jv(0,x)**2 - scipy.special.jv(1,x)**2)
    return frac_P

# Function returns positions of smaller circles of radius R_small packed within larger circle of radius R_large. 
# The factor f determines the distance of the circles, it is 1 if they are touching, and larger if they are further apart, 
# so the distance of two points in radial direction is f*2*R_small and in angular direction is  r / (f*R_small) with r being the radial distance for the center

def packed_circle(R_large, R_small, f): 
    # Even Polar Grid (Regular radial and angular steps)
    center_x, center_y = 0, 0
    radius = R_large - R_small

    # Grid resolution
    radial_steps = floor(R_large/(f*2*R_small))  #4   # Number of rings
    #angular_steps = 10      # Points per ring

    x_points = [0]
    y_points = [0]

    for r_step in range(1, radial_steps+1):

        r = radius * r_step / radial_steps

        angular_steps = floor(np.pi * r / (f*R_small))

        for theta_step in range(angular_steps):

            angle = 2 * np.pi * theta_step / angular_steps
            x = center_x + r * np.cos(angle)
            y = center_y + r * np.sin(angle)
            x_points.append(x)
            y_points.append(y)
        
    return x_points, y_points

# Function returns positions of N smaller circles of radius R_small arranged on a polar grid and the radius of the outermost circle . 
# The factor f determines the distance of the circles, it is 1 if they are touching/as close as possible, and larger if they are further apart



def packed_circle_constN(N, R_small, f): 
    # Even Polar Grid (Regular radial and angular steps)
    center_x, center_y = 0, 0

    x_points = [0]
    y_points = [0]

    r_step = 1
    n = 1

    while n < N:

        r = r_step * 2* R_small * f   

        angular_steps = floor(np.pi * r / (f * R_small))

        if angular_steps > N-n: 
            angular_steps = N-n 

        for theta_step in range(angular_steps):

            angle = 2 * np.pi * theta_step / angular_steps
            x = center_x + r * np.cos(angle)
            y = center_y + r * np.sin(angle)
            x_points.append(x)
            y_points.append(y)
        
        r_step += 1
        n += angular_steps
        
    return x_points, y_points, r

# function returns packed circle aperture similar to packed_circle_constN, only that they are distributed in a different fashion: 
# The input is an array containing the number of cirles per ring N_i, which are then distributed along each ring
# the distance of the rings to each other is 2*R_small*f, where R_small is the radius of the small circles  
# returns the x and y coordinates of the centers of the circles, as well as the radius of the outermost ring
  

def packed_circle_constN_v2(N_i, R_small, f):

    center_x, center_y = 0, 0

    x_points = [center_x]
    y_points = [center_y]

    r_step = 1 # indicates current ring number, starting with 1, which is the first ring around the center circle

    for i in range(len(N_i)):

        N = N_i[i]

        r = r_step * 2* R_small * f 

        for j in range(N):

            angle = j * (360 / N)  # Calculate the angle for each circle

            x = center_x + r * np.cos(np.radians(angle))
            y = center_y + r * np.sin(np.radians(angle))

            x_points.append(x)
            y_points.append(y)

        r_step += 1

    return np.array(x_points), np.array(y_points), r

# function returns packed circle aperture similar to packed_circle_constN, only that they are distributed in a different fashion: 
# N circles are distributed randomly within the large rircle of radius R_large such that they do not overlap
  

def packed_circle_constN_random(N, R_small, R_large):

    center_x, center_y = 0, 0

    #place two circles at each end of the diameter of the large circle to ensure that the baseline stays the same 

    x_points = [center_x - R_large + R_small, center_x + R_large - R_small]
    y_points = [center_y, center_y]
    n = 2

    if N < 2:
        raise ValueError("N must be at least 2 to place two circles at the ends of the diameter and ensure the baseline is the diameter of the large circle.")

    while n < N:

        print('circle', n)

        r = np.random.uniform(0, R_large - R_small) # random radius for the circle center, ensuring that the circle does not go beyond the large circle

        angle = np.random.uniform(0, 2*np.pi)  # random angle for the circle center

        x = center_x + r * np.cos(angle)
        y = center_y + r * np.sin(angle)

        # check if the new circle overlaps with any of the existing circles and if it is within large circle
        overlap = False

        #for j in range(len(x_points)):
        #    if np.sqrt((x - x_points[j])**2 + (y - y_points[j])**2) < 2*R_small:
        #        overlap = True

        if np.any((x - np.array(x_points))**2 + (y - np.array(y_points))**2 < (2*R_small)**2):
            overlap = True

        if not overlap:
            x_points.append(x)
            y_points.append(y)
            n += 1


        
    return np.array(x_points), np.array(y_points)