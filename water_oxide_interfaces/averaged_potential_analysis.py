"""
Module containing scripts that analyze and plot the layer-averaged electrostatic potentials normal to the oxide
surface in an explicitly solvated system
"""
import argparse
import copy
import macrodensity as md
import os
import shutil
import glob
import tarfile

def generate_planar_average_potential(input_dir):
    """
    Control function to check if a planar average potential has been computed, and if so, skip the calculation.
    """
    __planar_averaged_potential_dir = f"{input_dir}/planar_averaged_potential"
    __planar_averaged_potential_dir = os.path.abspath(__planar_averaged_potential_dir)
    if not os.path.exists(__planar_averaged_potential_dir):
        os.makedirs(__planar_averaged_potential_dir)

    #now loop through the tar.gz files in the input directory and check if the planar average potential has been computed
    tar_files = glob.glob(f"{input_dir}/potential_calcs/*completed.tar.gz")
    completed_count = 1
    for tar_file in tar_files:
        with tarfile.open(tar_file) as tar:
            for member in tar:
                if ("LOCPOT" in member.name):
                    __config_id = int(member.name.split("/")[-2].split("_")[-1])
                    print(f"Found LOCPOT for config {__config_id}")
                    planar_average_potential_file = f"planar_av_pot_config_{__config_id}.dat"
                    planar_average_potential_file = os.path.join(__planar_averaged_potential_dir, planar_average_potential_file)
                    if not os.path.exists(planar_average_potential_file):
                        print(f"Planar average potential for config {__config_id} not found. Computing now...")
                        #extract the LOCPOT file from the tar file and save it to a temporary directory
                        temp_dir = f"{__planar_averaged_potential_dir}/tmp"
                        if not os.path.exists(temp_dir):
                            os.makedirs(temp_dir)

                        file_obj = tar.extractfile(member)
                        with open(os.path.join(temp_dir, "LOCPOT"), "wb") as f:
                            f.write(file_obj.read())
                        f.close()

                        # Now compute the planar average potential using macrodensity
                        cwd = os.getcwd()
                        os.chdir(temp_dir)
                        md.plot_planar_average(
                            lattice_vector=1,  
                            input_file="LOCPOT", output_file=planar_average_potential_file)
                        #shutil.copy(planar_average_potential_file, __planar_averaged_potential_dir)
                        # Remove the temporary directory
                        os.chdir(cwd)
                        shutil.rmtree(temp_dir)
                    else:
                        print(f"Planar average potential for config {__config_id} already computed. Skipping...")
                    print(f"===================Completed {completed_count}===================")
                    completed_count += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze and plot the layer-averaged electrostatic potentials normal to the oxide surface in an explicitly solvated system"
    )
    parser.add_argument("--input_dir",type=str,required=True,help="Path to the directory containing the input files")
    parser.add_argument("--generate_planar_average_potential",action="store_true",help="Flag to generate the planar averaged potential")
    args = parser.parse_args()

    if args.generate_planar_average_potential:
        generate_planar_average_potential(args.input_dir)
